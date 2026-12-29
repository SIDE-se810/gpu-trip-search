import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import { headerEngineLabel, type GpuNameState } from "./engineLabel";
import {
  FALLBACK_THREAD_INIT,
  threadInitFromTopology,
  type ThreadTopology,
} from "./threadInit";

// ---------------------------------------------------------------------
// DTOs (mirror the Rust backend; serde camelCase)
// ---------------------------------------------------------------------

type PatternReport = {
  source: string;
  ok: boolean;
  error: string | null;
  preview: string | null;
  warnings: string[];
  expectedTrials: number | null;
};

type Progress = {
  state: string;
  nextCounter: number;
  totalTrials: number;
  totalHits: number;
  instantSpeed: number;
  avgSpeed: number;
  peakSpeed: number;
  elapsedSecs: number;
  etaSecs: number | null;
  progressRatio: number | null;
  keySpaceRatio: number;
};

type Hit = {
  counter: number;
  key: string;
  trip: string;
  pattern: string;
};

type Finished = {
  state: string; // completed | interrupted | error
  error: string | null;
  totalTrials: number;
  totalHits: number;
  nextCounter: number;
};

type SessionInfo = {
  board: string;
  scheme: string;
  digits: number;
  patterns: string[];
  previews: string[];
  charset: string;
  keyLength: number;
  startCounter: number;
  endCounter: number | null;
  nextCounter: number;
  totalTrials: number;
  totalHits: number;
  elapsedSecs: number;
  state: string;
  resumable: boolean;
  engine: string | null;
  cpuThreads: number | null;
  spaceTotal: string;
  hits: Hit[];
};

type SpaceInfo = {
  byteLength: number;
  charMin: number;
  charMax: number;
  shapes: number;
  total: string;
};

type BenchProgress = {
  engine: string;
  label: string;
  digits: number;
  counters: number;
  elapsedSecs: number;
  rate: number;
};

type BenchResult = {
  engine: string;
  label: string;
  digits: number;
  counters: number;
  elapsedSecs: number;
  avgSpeed: number;
  hits: number;
  cancelled: boolean;
};

type BenchFinished = {
  results: BenchResult[];
  cancelled: boolean;
  error: string | null;
};

type BenchRun = {
  at: string;
  results: BenchResult[];
  cancelled: boolean;
};

type StatusKind = "idle" | "running" | "stopping" | "resumable" | "completed" | "error";

// ---------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------

function fmtSpeed(v: number): string {
  if (!isFinite(v) || v <= 0) return "0 trips/s";
  if (v >= 1e9) return `${(v / 1e9).toFixed(2)} G trips/s`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)} M trips/s`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)} K trips/s`;
  return `${Math.round(v)} trips/s`;
}

function fmtCount(v: number): string {
  return v.toLocaleString("en-US");
}

const SUPERSCRIPTS: Record<string, string> = {
  "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
  "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻",
};

/// Format a decimal-string space total (may exceed u64) as
/// 約2.05×10²⁷ style text.
function fmtSpaceTotal(total: string): string {
  const v = Number(total);
  if (!isFinite(v) || v <= 0) return total;
  if (v < 1e15) return `約${Math.round(v).toLocaleString("en-US")}`;
  const [mant, exp] = v.toExponential(2).split("e");
  const sup = exp
    .replace("+", "")
    .split("")
    .map((c) => SUPERSCRIPTS[c] ?? c)
    .join("");
  return `約${mant}×10${sup}`;
}

function fmtTrials(v: number | null): string {
  if (v == null || !isFinite(v)) return "—";
  if (v >= 1e12) return `約${(v / 1e12).toFixed(1)}兆回`;
  if (v >= 1e8) return `約${(v / 1e8).toFixed(1)}億回`;
  if (v >= 1e4) return `約${(v / 1e4).toFixed(1)}万回`;
  return `約${Math.round(v).toLocaleString("en-US")}回`;
}

function fmtDuration(secs: number | null): string {
  if (secs == null || !isFinite(secs)) return "—";
  const s = Math.max(0, Math.round(secs));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h}時間${m}分`;
  if (m > 0) return `${m}分${r}秒`;
  return `${r}秒`;
}

// Phase 19 (F1): only the latest this-many hits are rendered as
// DOM rows. Rendering thousands of rows (e.g. a loaded session
// with 1,265 hits) made every keystroke re-render the whole
// table. The full list always remains in hits.txt / hits.csv.
const HIT_RENDER_CAP = 200;

/// Local-time stamp for an archive folder name:
/// `YYYYMMDD-HHMMSS` (Phase 20). The backend validates the
/// charset and appends `-2`, `-3`, … on collisions.
function localStamp(d = new Date()): string {
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

const BOARDS = [
  { name: "5ch", enabled: true },
  { name: "ふたば", enabled: false },
  { name: "2ch.sc", enabled: false },
  { name: "おーぷん2ちゃんねる", enabled: false },
];

// ---------------------------------------------------------------------

export default function App() {
  const [digits, setDigits] = useState<10 | 12>(12);
  const [charset, setCharset] = useState<"alnum62" | "sjis" | "symbols">("alnum62");
  const [spaceInfo, setSpaceInfo] = useState<SpaceInfo | null>(null);
  const [engine, setEngine] = useState<"gpu" | "cpu">("gpu");
  // Phase 24: the thread slider initialises from the
  // machine's real topology (fetched at startup below); until
  // the backend answers, the neutral fallback from
  // threadInit.ts applies — never a count tuned to one PC.
  const [threads, setThreads] = useState(FALLBACK_THREAD_INIT.threads);
  const [maxThreads, setMaxThreads] = useState(FALLBACK_THREAD_INIT.maxThreads);
  // Phase 23: real OpenCL device name for the header label,
  // fetched from the backend at startup (never hardcoded).
  const [gpuName, setGpuName] = useState<GpuNameState>({ status: "loading" });
  const [rows, setRows] = useState<string[]>(["^TRIP"]);
  const [reports, setReports] = useState<Map<number, PatternReport>>(new Map());
  const [sessionDir, setSessionDir] = useState("");
  const [maxTrials, setMaxTrials] = useState("");
  const [running, setRunning] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [hits, setHits] = useState<Hit[]>([]);
  const [status, setStatus] = useState<StatusKind>("idle");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [info, setInfo] = useState<SessionInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  // Phase 20: when 開始 targets a folder that already holds a
  // session, the backend reports SESSION_EXISTS and the user
  // chooses in a dialog: archive the old session into
  // _archive/<timestamp>/ and start fresh in the same folder,
  // resume the old session (offered when the current settings
  // are identical to it), or cancel. Nothing is ever deleted.
  const [archivePrompt, setArchivePrompt] = useState<{
    info: SessionInfo | null;
    sameIdentity: boolean;
  } | null>(null);
  const [archiving, setArchiving] = useState(false);
  // Phase 19 (F1): hit events are buffered and flushed into React
  // state ~4x/s. A fast search can produce dozens of hits per
  // second; one setState (and full list re-render) per hit froze
  // the UI. The buffer is display-only — every hit is always
  // recorded in the session's hits.csv / hits.txt by the backend.
  const hitBufferRef = useRef<Hit[]>([]);
  const flushHits = useCallback(() => {
    if (hitBufferRef.current.length === 0) return;
    const batch = hitBufferRef.current;
    hitBufferRef.current = [];
    setHits((prev) => [...prev, ...batch]);
  }, []);

  // ---- benchmark mode ----
  const [mode, setMode] = useState<"search" | "bench">("search");
  const [benchRunning, setBenchRunning] = useState(false);
  const [benchLive, setBenchLive] = useState<Map<string, BenchProgress>>(new Map());
  const [benchHistory, setBenchHistory] = useState<BenchRun[]>([]);
  const [benchError, setBenchError] = useState<string | null>(null);

  const activePatterns = useMemo(
    () => rows.map((r) => r.trim()).filter((r) => r.length > 0),
    [rows],
  );
  // Map from active-pattern index -> original row index.
  const activeRowIdx = useMemo(() => {
    const out: number[] = [];
    rows.forEach((r, i) => {
      if (r.trim().length > 0) out.push(i);
    });
    return out;
  }, [rows]);

  const hasError = activePatterns.length > 0 && activeRowIdx.some((rowIdx, k) => {
    const rep = reports.get(k);
    return rep != null && !rep.ok;
  });
  const allValidated =
    activePatterns.length > 0 &&
    activeRowIdx.every((_, k) => reports.get(k)?.ok === true);

  // ---- header device name (Phase 23) ----
  useEffect(() => {
    let cancelled = false;
    invoke<string | null>("get_device_name")
      .then((name) => {
        if (cancelled) return;
        setGpuName(
          name ? { status: "ready", name } : { status: "unavailable" },
        );
      })
      .catch(() => {
        if (!cancelled) setGpuName({ status: "unavailable" });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // ---- thread slider topology (Phase 24) ----
  useEffect(() => {
    let cancelled = false;
    invoke<ThreadTopology>("get_thread_topology")
      .then((topo) => {
        if (cancelled) return;
        const init = threadInitFromTopology(topo);
        setThreads(init.threads);
        setMaxThreads(init.maxThreads);
      })
      .catch(() => {
        // Keep the neutral fallback; the slider stays usable.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // ---- key-space info for the selected mode ----
  useEffect(() => {
    invoke<SpaceInfo>("get_space_info", { charset, digits })
      .then(setSpaceInfo)
      .catch(() => setSpaceInfo(null));
  }, [charset, digits]);

  // ---- live validation (debounced) ----
  useEffect(() => {
    if (activePatterns.length === 0) {
      setReports(new Map());
      return;
    }
    const t = setTimeout(() => {
      invoke<PatternReport[]>("validate_patterns", {
        patterns: activePatterns,
        digits,
      })
        .then((reps) => {
          const m = new Map<number, PatternReport>();
          reps.forEach((rep, k) => m.set(k, rep));
          setReports(m);
        })
        .catch(() => {
          /* backend unavailable (e.g. plain browser dev) */
        });
    }, 250);
    return () => clearTimeout(t);
  }, [activePatterns, digits]);

  // ---- events ----
  useEffect(() => {
    const unlistens: UnlistenFn[] = [];
    (async () => {
      unlistens.push(
        await listen<Progress>("progress", (e) => setProgress(e.payload)),
      );
      unlistens.push(
        await listen<Hit>("hit", (e) => {
          hitBufferRef.current.push(e.payload);
        }),
      );
      unlistens.push(
        await listen<BenchProgress>("bench_progress", (e) => {
          setBenchLive((prev) => {
            const m = new Map(prev);
            m.set(`${e.payload.engine}:${e.payload.digits}`, e.payload);
            return m;
          });
        }),
      );
      unlistens.push(
        await listen<BenchFinished>("bench_finished", (e) => {
          const f = e.payload;
          setBenchRunning(false);
          // Phase 23: the benchmark's GPU label is the backend's
          // device name — adopt it as the header's source too.
          const gpuRes = f.results.find((r) => r.engine === "gpu");
          if (gpuRes) setGpuName({ status: "ready", name: gpuRes.label });
          if (f.error) {
            setBenchError(f.error);
          } else if (f.results.length > 0) {
            setBenchHistory((prev) =>
              [
                {
                  at: new Date().toLocaleString("ja-JP"),
                  results: f.results,
                  cancelled: f.cancelled,
                },
                ...prev,
              ].slice(0, 5),
            );
          }
        }),
      );
      unlistens.push(
        await listen<Finished>("finished", (e) => {
          const f = e.payload;
          flushHits();
          setRunning(false);
          setStopping(false);
          if (f.state === "completed") {
            setStatus("completed");
            setErrorMsg(null);
          } else if (f.state === "interrupted") {
            setStatus("resumable");
            setErrorMsg(null);
          } else {
            setStatus("error");
            setErrorMsg(f.error ?? "不明なエラーが発生しました");
          }
        }),
      );
    })().catch(() => {});
    return () => {
      unlistens.forEach((u) => u());
    };
  }, []);

  // Phase 19 (F1): flush buffered hits ~4x/s. (The old per-hit
  // scrollIntoView effect was removed: it forced a layout pass on
  // every hit and was a major contributor to the freeze.)
  useEffect(() => {
    const t = setInterval(flushHits, 250);
    return () => clearInterval(t);
  }, [flushHits]);

  // ---- actions ----
  const pickDir = useCallback(async () => {
    const picked = await open({ directory: true, multiple: false });
    if (typeof picked === "string") {
      setSessionDir(picked);
      setInfo(null);
      setInfoError(null);
    }
  }, []);

  const start = useCallback(async () => {
    setErrorMsg(null);
    setInfoError(null);
    hitBufferRef.current = [];
    setHits([]);
    setProgress(null);
    const mt = maxTrials.trim() === "" ? null : Number(maxTrials.trim());
    try {
      await invoke("start_search", {
        req: {
          digits,
          patterns: activePatterns,
          sessionDir,
          maxTrials: mt != null && isFinite(mt) && mt > 0 ? Math.floor(mt) : null,
          endCounter: null,
          engine,
          threads,
          charset,
        },
      });
      setRunning(true);
      setStatus("running");
    } catch (e) {
      const msg = String(e);
      if (msg.startsWith("SESSION_EXISTS")) {
        // Phase 20: the folder already holds a session. Load
        // its info for the choice dialog (and the sidebar, so
        // キャンセル後にそのまま「再開」へ進める) and let the
        // user decide: archive + restart, resume, or cancel.
        let loaded: SessionInfo | null = null;
        try {
          loaded = await invoke<SessionInfo>("get_session_info", {
            sessionDir,
          });
          setInfo(loaded);
        } catch {
          loaded = null;
        }
        const sameIdentity =
          loaded != null &&
          loaded.digits === digits &&
          loaded.charset === charset &&
          loaded.patterns.length === activePatterns.length &&
          loaded.patterns.every((p, i) => p === activePatterns[i]);
        setArchivePrompt({ info: loaded, sameIdentity });
        return;
      }
      setStatus("error");
      setErrorMsg(msg);
    }
  }, [digits, activePatterns, sessionDir, maxTrials, engine, threads, charset]);

  const stop = useCallback(async () => {
    setStopping(true);
    try {
      await invoke<boolean>("stop_search");
    } catch {
      /* ignore */
    }
  }, []);

  const loadInfo = useCallback(async () => {
    setInfoError(null);
    setInfo(null);
    try {
      const i = await invoke<SessionInfo>("get_session_info", {
        sessionDir,
      });
      setInfo(i);
      setHits(i.hits);
      setProgress(null);
    } catch (e) {
      setInfoError(String(e));
    }
  }, [sessionDir]);

  const startBench = useCallback(async () => {
    setBenchError(null);
    setBenchLive(new Map());
    try {
      await invoke("start_benchmark", { threads });
      setBenchRunning(true);
    } catch (e) {
      setBenchError(String(e));
    }
  }, [threads]);

  const stopBench = useCallback(async () => {
    try {
      await invoke<boolean>("stop_benchmark");
    } catch {
      /* ignore */
    }
  }, []);

  const resume = useCallback(async () => {
    setErrorMsg(null);
    try {
      await invoke("resume_search", { sessionDir, engine, threads });
      setRunning(true);
      setStatus("running");
    } catch (e) {
      setStatus("error");
      setErrorMsg(String(e));
    }
  }, [sessionDir, engine, threads]);

  // Phase 20: archive the folder's existing session into
  // _archive/<local timestamp>/, then retry the start in the
  // same (now empty) folder.
  const confirmArchive = useCallback(async () => {
    setArchiving(true);
    try {
      await invoke<string>("archive_session", {
        sessionDir,
        stamp: localStamp(),
      });
      setArchivePrompt(null);
      setInfo(null);
      await start();
    } catch (e) {
      setArchivePrompt(null);
      setStatus("error");
      setErrorMsg(String(e));
    } finally {
      setArchiving(false);
    }
  }, [sessionDir, start]);

  // Phase 20: the dialog's 「このまま再開」 — close the dialog
  // and resume the existing session as-is.
  const resumeFromPrompt = useCallback(async () => {
    setArchivePrompt(null);
    await resume();
  }, [resume]);

  // ---- pattern row editing ----
  const setRow = (i: number, v: string) =>
    setRows((prev) => prev.map((r, k) => (k === i ? v : r)));
  const removeRow = (i: number) =>
    setRows((prev) => (prev.length <= 1 ? [""] : prev.filter((_, k) => k !== i)));
  const addRow = () => setRows((prev) => [...prev, ""]);
  const pasteRows = (i: number, text: string) => {
    const parts = text.split(/\r?\n/).map((s) => s.trim()).filter((s) => s !== "");
    if (parts.length <= 1) return false;
    setRows((prev) => {
      const next = [...prev];
      next.splice(i, 1, ...parts);
      return next;
    });
    return true;
  };

  const statusPill = (() => {
    switch (status) {
      case "running":
        return { label: stopping ? "保存中…" : "実行中", cls: "bg-accent/20 text-accent" };
      case "resumable":
        return { label: "再開可能", cls: "bg-warn/20 text-warn" };
      case "completed":
        return { label: "完了", cls: "bg-ok/20 text-ok" };
      case "error":
        return { label: "エラー", cls: "bg-danger/20 text-danger" };
      default:
        return { label: "停止中", cls: "bg-card2 text-sub" };
    }
  })();

  const ratio = progress?.progressRatio ?? progress?.keySpaceRatio ?? 0;
  const ratioLabel =
    progress?.progressRatio != null
      ? `${(progress.progressRatio * 100).toFixed(2)}%（探索範囲に対する進捗）`
      : "キー空間全体に対する進捗（上限未設定）";

  const canStart =
    !running && !benchRunning && allValidated && !hasError && sessionDir.trim() !== "";
  // Phase 19 (F3): resume always uses the session's own recorded
  // patterns — the backend ignores the pattern rows in the UI.
  // If the rows differ from the loaded session's patterns, the
  // old behaviour silently resumed the session's (old) pattern;
  // now 再開 is disabled and the mismatch is spelled out instead.
  const patternsMatchSession =
    info != null &&
    activePatterns.length === info.patterns.length &&
    activePatterns.every((p, i) => p === info.patterns[i]);
  const canResume =
    !running &&
    info?.resumable === true &&
    sessionDir.trim() !== "" &&
    (info?.engine == null || info.engine === engine) &&
    patternsMatchSession;

  return (
    <div className="flex h-full">
      {/* ---------- left sidebar ---------- */}
      <aside className="flex w-72 shrink-0 flex-col gap-4 overflow-y-auto p-4">
        <div className="rounded-2xl bg-card p-4 shadow">
          <h2 className="mb-2 text-sm font-semibold text-sub">掲示板</h2>
          <div className="flex flex-col gap-1.5">
            {BOARDS.map((b) => (
              <label
                key={b.name}
                className={`flex items-center gap-2 text-sm ${b.enabled ? "" : "text-sub"}`}
              >
                <input
                  type="checkbox"
                  checked={b.enabled}
                  disabled={!b.enabled}
                  readOnly={b.enabled}
                  className="accent-cyan-500"
                />
                {b.name}
                {!b.enabled && <span className="text-xs">（未実装）</span>}
              </label>
            ))}
          </div>
        </div>

        <div className="rounded-2xl bg-card p-4 shadow">
          <h2 className="mb-2 text-sm font-semibold text-sub">トリップ桁数</h2>
          <div className="flex overflow-hidden rounded-xl border border-line">
            {([12, 10] as const).map((d) => (
              <button
                key={d}
                disabled={running}
                onClick={() => setDigits(d)}
                className={`flex-1 px-3 py-2 text-sm font-semibold transition ${
                  digits === d
                    ? "bg-accent text-[#06222b]"
                    : "bg-card2 text-sub hover:text-main"
                } disabled:opacity-50`}
              >
                {d}桁
                <span className="ml-1 text-xs font-normal">
                  {d === 12 ? "SHA-1" : "DES"}
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-2xl bg-card p-4 shadow">
          <h2 className="mb-2 text-sm font-semibold text-sub">検索エンジン</h2>
          <div className="flex overflow-hidden rounded-xl border border-line">
            {(
              [
                ["gpu", "GPU"],
                ["cpu", "CPU"],
              ] as const
            ).map(([e, label]) => (
              <button
                key={e}
                disabled={running}
                onClick={() => setEngine(e)}
                className={`flex-1 px-3 py-2 text-sm font-semibold transition ${
                  engine === e
                    ? "bg-accent text-[#06222b]"
                    : "bg-card2 text-sub hover:text-main"
                } disabled:opacity-50`}
              >
                {label}
                <span className="ml-1 text-xs font-normal">
                  {e === "gpu" ? "OpenCL" : "ネイティブ"}
                </span>
              </button>
            ))}
          </div>
          {engine === "cpu" && (
            <div className="mt-3">
              <label className="flex items-center justify-between text-xs text-sub">
                スレッド数
                <span className="font-mono text-sm text-main">{threads}</span>
              </label>
              <input
                type="range"
                min={1}
                max={maxThreads}
                step={1}
                value={threads}
                disabled={running}
                onChange={(e) => setThreads(Number(e.target.value))}
                className="mt-1 w-full accent-cyan-500"
              />
              <p className="mt-1 text-xs leading-relaxed text-sub">
                初期値はこのPCの物理コア数です。物理コア数を超える設定は
                SMT（同時マルチスレッディング）を使うため、伸びは緩やかになります。
                再開時はセッションと異なるスレッド数でも構いません。
              </p>
            </div>
          )}
          {engine === "gpu" && (
            <p className="mt-2 text-xs leading-relaxed text-sub">
              GPU（OpenCL）で探索します。CPU
              エンジンは方式Aで GPU の約2割の速度です。
            </p>
          )}
        </div>

        <div className="rounded-2xl bg-card p-4 shadow">
          <h2 className="mb-2 text-sm font-semibold text-sub">キー設定</h2>
          <div className="flex overflow-hidden rounded-xl border border-line">
            {(
              [
                ["alnum62", "英数字62"],
                ["sjis", "SJIS 全文"],
              ] as const
            ).map(([c, label]) => (
              <button
                key={c}
                disabled={running}
                onClick={() => setCharset(c)}
                className={`flex-1 px-3 py-2 text-sm font-semibold transition ${
                  charset === c
                    ? "bg-accent text-[#06222b]"
                    : "bg-card2 text-sub hover:text-main"
                } disabled:opacity-50`}
              >
                {label}
              </button>
            ))}
          </div>
          {charset !== "sjis" ? (
            <dl className="mt-3 space-y-1 text-sm">
              <div className="flex justify-between">
                <dt className="text-sub">キー長</dt>
                <dd>{digits === 12 ? "12文字" : "8文字"}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-sub">変換順序</dt>
                <dd className="font-mono text-xs leading-5">
                  {charset === "symbols"
                    ? "0-9 → A-Z → a-z → 記号"
                    : "0-9 → A-Z → a-z"}
                </dd>
              </div>
              {spaceInfo && (
                <div className="flex justify-between">
                  <dt className="text-sub">総空間</dt>
                  <dd>{fmtSpaceTotal(spaceInfo.total)}</dd>
                </div>
              )}
            </dl>
          ) : (
            <dl className="mt-3 space-y-1 text-sm">
              <div className="flex justify-between">
                <dt className="text-sub">キー長</dt>
                <dd>
                  {spaceInfo
                    ? `${spaceInfo.byteLength}バイト固定`
                    : digits === 12
                      ? "12バイト固定"
                      : "8バイト固定"}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-sub">文字数</dt>
                <dd>
                  {spaceInfo
                    ? `${spaceInfo.charMin}〜${spaceInfo.charMax}文字`
                    : "—"}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-sub">形状数</dt>
                <dd>{spaceInfo ? `${spaceInfo.shapes}通り` : "—"}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-sub">総空間</dt>
                <dd>{spaceInfo ? fmtSpaceTotal(spaceInfo.total) : "—"}</dd>
              </div>
            </dl>
          )}
          {charset === "sjis" && digits === 12 && (
            <p className="mt-2 text-xs leading-relaxed text-sub">
              方式Bの総空間は約2.05×10²⁷です。列挙は全形状をインターリーブして進むため、到達可能な先頭2⁶⁴件の中でも2バイト文字を含むキーが現れます（各形状の先頭付近のみ。方式Aは全空間に到達可能）。
            </p>
          )}
          {charset === "sjis" && digits === 10 && (
            <p className="mt-2 text-xs leading-relaxed text-sub">
              方式AはDESが使う先頭8バイトのみを列挙します（残り2バイトはトリップに影響しません）。ヒットしたキーは8バイトの前置部分として記録されます。
            </p>
          )}
          {charset === "symbols" && digits === 12 && (
            <p className="mt-2 text-xs leading-relaxed text-sub">
              方式Bでは先頭文字に # と $ は使えません（12バイト以上のキーでは方式Bとして扱われないため、先頭のみ91文字）。総空間は約4.10×10²³です。
            </p>
          )}
          {charset === "symbols" && digits === 10 && (
            <p className="mt-2 text-xs leading-relaxed text-sub">
              記号はキーの全位置で使えます（salt位置の記号も仕様通りに処理されます）。
            </p>
          )}
          <label className="mt-2 flex items-center gap-2 text-sm text-sub">
            <input
              type="checkbox"
              checked={charset === "symbols"}
              disabled={running || charset === "sjis"}
              onChange={(e) =>
                setCharset(e.target.checked ? "symbols" : "alnum62")
              }
              className="accent-cyan-500"
            />
            記号を追加
            <span className="text-xs">（英数字62＋記号31＝93文字）</span>
          </label>
        </div>

        <div className="rounded-2xl bg-card p-4 shadow">
          <h2 className="mb-2 text-sm font-semibold text-sub">セッション</h2>
          <button
            onClick={pickDir}
            className="w-full rounded-xl bg-card2 px-3 py-2 text-sm hover:bg-line/40"
          >
            セッションフォルダを選ぶ
          </button>
          <p className="mt-2 break-all font-mono text-xs text-sub">
            {sessionDir || "（未選択）"}
          </p>
          <label className="mt-3 block text-xs text-sub">
            最大試行回数（空欄 = 無制限）
            <input
              value={maxTrials}
              onChange={(e) => setMaxTrials(e.target.value.replace(/[^0-9]/g, ""))}
              disabled={running}
              placeholder="例: 100000000"
              className="mt-1 w-full rounded-lg border border-line bg-card2 px-2 py-1.5 font-mono text-sm text-main outline-none focus:border-accent"
            />
          </label>
          <div className="mt-3 flex gap-2">
            <button
              onClick={start}
              disabled={!canStart}
              className="flex-1 rounded-xl bg-accent px-3 py-2 text-sm font-bold text-[#06222b] transition disabled:cursor-not-allowed disabled:opacity-40"
            >
              開始
            </button>
            <button
              onClick={stop}
              disabled={!running || stopping}
              className="flex-1 rounded-xl bg-card2 px-3 py-2 text-sm font-semibold hover:bg-line/40 disabled:cursor-not-allowed disabled:opacity-40"
            >
              停止
            </button>
          </div>
          <div className="mt-2 flex gap-2">
            <button
              onClick={loadInfo}
              disabled={running || sessionDir.trim() === ""}
              className="flex-1 rounded-xl bg-card2 px-3 py-2 text-sm hover:bg-line/40 disabled:cursor-not-allowed disabled:opacity-40"
            >
              セッション読込
            </button>
            <button
              onClick={resume}
              disabled={!canResume}
              className="flex-1 rounded-xl bg-card2 px-3 py-2 text-sm font-semibold hover:bg-line/40 disabled:cursor-not-allowed disabled:opacity-40"
            >
              再開
            </button>
          </div>
          {info && info.resumable && !patternsMatchSession && (
            <p className="mt-2 text-xs text-warn">
              セッションのパターン（{info.patterns.join(" / ")}
              ）と現在の入力が異なるため再開できません。再開はセッションのパターン{" "}
              {info.patterns.join(" / ")}
              で行われます。パターンを変更する場合は新しいフォルダで開始してください。
            </p>
          )}
          {infoError && (
            <p className="mt-2 text-xs text-danger">{infoError}</p>
          )}
          {info && (
            <dl className="mt-3 space-y-1 border-t border-line pt-2 text-xs">
              <div className="flex justify-between">
                <dt className="text-sub">保存済み設定</dt>
                <dd>
                  {info.digits}桁 / {info.scheme}方式
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-sub">文字種</dt>
                <dd>
                  {info.charset === "sjis"
                    ? "SJIS 全文"
                    : info.charset === "symbols"
                      ? "英数字＋記号 93文字"
                      : "英数字 62文字"}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-sub">エンジン</dt>
                <dd>
                  {info.engine === "cpu"
                    ? `CPU${info.cpuThreads ? `（${info.cpuThreads}スレッド）` : ""}`
                    : info.engine === "gpu"
                      ? "GPU"
                      : "記録なし（旧セッション）"}
                </dd>
              </div>
              {info.engine != null && info.engine !== engine && (
                <p className="text-xs text-warn">
                  選択中のエンジン（{engine.toUpperCase()}）と異なるため再開できません。エンジンを切り替えてください。
                </p>
              )}
              <div className="flex justify-between">
                <dt className="text-sub">パターン</dt>
                <dd className="font-mono">{info.patterns.join(" ")}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-sub">次カウンタ</dt>
                <dd className="font-mono">{fmtCount(info.nextCounter)}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-sub">累計試行</dt>
                <dd className="font-mono">{fmtCount(info.totalTrials)}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-sub">状態</dt>
                <dd>{info.resumable ? "再開可能" : info.state}</dd>
              </div>
            </dl>
          )}
        </div>
      </aside>

      {/* ---------- main ---------- */}
      <main className="flex min-w-0 flex-1 flex-col gap-4 overflow-y-auto p-4">
        <div className="flex items-center gap-3">
          <h1 className="text-lg font-bold">GPUトリップ検索</h1>
          <span className={`rounded-full px-3 py-1 text-xs font-semibold ${statusPill.cls}`}>
            {statusPill.label}
          </span>
          <span className="text-xs text-sub">
            {headerEngineLabel(engine, threads, gpuName)}
          </span>
          <div className="ml-auto flex overflow-hidden rounded-xl border border-line">
            {(
              [
                ["search", "検索"],
                ["bench", "ベンチマーク"],
              ] as const
            ).map(([m, label]) => (
              <button
                key={m}
                disabled={running || benchRunning}
                onClick={() => setMode(m)}
                className={`px-3 py-1.5 text-sm font-semibold transition ${
                  mode === m
                    ? "bg-accent text-[#06222b]"
                    : "bg-card2 text-sub hover:text-main"
                } disabled:opacity-50`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {errorMsg && (
          <div className="rounded-2xl border border-danger/50 bg-danger/10 px-4 py-3 text-sm text-danger">
            {errorMsg}
          </div>
        )}

        {/* Phase 20: the folder already holds a session — offer
            to archive it into _archive/ and start fresh, instead
            of failing with the raw engine error. */}
        {archivePrompt && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
            <div className="w-full max-w-md rounded-2xl bg-card p-5 shadow">
              <h2 className="text-sm font-semibold">
                このフォルダには既存のセッションがあります
              </h2>
              {archivePrompt.info ? (
                <dl className="mt-3 space-y-1 text-sm">
                  <div className="flex justify-between">
                    <dt className="text-sub">保存済み設定</dt>
                    <dd>
                      {archivePrompt.info.digits}桁 / {archivePrompt.info.scheme}方式
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-sub">文字種</dt>
                    <dd>
                      {archivePrompt.info.charset === "sjis"
                        ? "SJIS 全文"
                        : archivePrompt.info.charset === "symbols"
                          ? "英数字＋記号 93文字"
                          : "英数字 62文字"}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-sub">パターン</dt>
                    <dd className="font-mono">
                      {archivePrompt.info.patterns.join(" ")}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-sub">累計試行</dt>
                    <dd className="font-mono">
                      {fmtCount(archivePrompt.info.totalTrials)}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-sub">ヒット</dt>
                    <dd className="font-mono">
                      {fmtCount(archivePrompt.info.totalHits)}件
                    </dd>
                  </div>
                </dl>
              ) : (
                <p className="mt-2 text-sm leading-relaxed text-sub">
                  セッション情報を読み込めませんでした。
                </p>
              )}
              {archivePrompt.sameIdentity ? (
                <p className="mt-3 text-sm leading-relaxed">
                  現在の設定（桁数・文字種・パターン）はこのセッションと
                  同じです。続きを検索する場合は「このまま再開」が自然です。
                  最初から検索し直す場合は、旧セッションを退避してから
                  開始できます。
                </p>
              ) : (
                <p className="mt-3 text-sm leading-relaxed">
                  旧セッションをフォルダ内の{" "}
                  <span className="font-mono">_archive</span>{" "}
                  へ退避すると、同じフォルダで新しい探索を開始できます。
                  退避したセッションは削除されず、退避先のフォルダを
                  指定すれば後から読み込み・再開できます。
                </p>
              )}
              <div className="mt-4 flex flex-col gap-2">
                <button
                  onClick={confirmArchive}
                  disabled={archiving}
                  className="rounded-xl bg-accent px-3 py-2 text-sm font-bold text-[#06222b] transition disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {archiving ? "退避中…" : "旧セッションを退避して新規開始"}
                </button>
                {archivePrompt.sameIdentity &&
                  archivePrompt.info?.resumable &&
                  (archivePrompt.info.engine == null ||
                    archivePrompt.info.engine === engine) && (
                    <button
                      onClick={resumeFromPrompt}
                      disabled={archiving}
                      className="rounded-xl bg-card2 px-3 py-2 text-sm font-semibold hover:bg-line/40 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      このまま再開
                    </button>
                  )}
                <button
                  onClick={() => setArchivePrompt(null)}
                  disabled={archiving}
                  className="rounded-xl bg-card2 px-3 py-2 text-sm hover:bg-line/40 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  キャンセル
                </button>
              </div>
            </div>
          </div>
        )}

        {mode === "bench" ? (
          <div className="flex flex-col gap-4">
            <div className="rounded-2xl bg-card p-5 shadow">
              <h2 className="text-sm font-semibold text-sub">ベンチマーク</h2>
              <p className="mt-2 text-sm leading-relaxed">
                方式B（12桁 SHA-1）と方式A（10桁 DES）を GPU と
                CPU（選択中のスレッド数）で約3秒ずつ実測します。
                ヒットの出ないパターンで計測するため、
                セッションファイルへの記録はありません。
              </p>
              <div className="mt-3 flex gap-2">
                <button
                  onClick={startBench}
                  disabled={benchRunning || running}
                  className="rounded-xl bg-accent px-4 py-2 text-sm font-bold text-[#06222b] transition disabled:cursor-not-allowed disabled:opacity-40"
                >
                  ベンチマーク開始
                </button>
                <button
                  onClick={stopBench}
                  disabled={!benchRunning}
                  className="rounded-xl bg-card2 px-4 py-2 text-sm font-semibold hover:bg-line/40 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  中止
                </button>
              </div>
              {benchError && (
                <p className="mt-2 text-sm text-danger">{benchError}</p>
              )}
            </div>

            {(
              [
                ["gpu", "GPU"],
                ["cpu", "CPU"],
              ] as const
            ).map(([eng, engLabel]) => {
              const sectionLabel =
                benchHistory[0]?.results.find((r) => r.engine === eng)
                  ?.label ??
                benchLive.get(`${eng}:12`)?.label ??
                benchLive.get(`${eng}:10`)?.label ??
                (eng === "cpu" ? `CPU（${threads}スレッド）` : "GPU");
              return (
                <div key={eng} className="flex flex-col gap-2">
                  <h3 className="font-mono text-xs text-sub">
                    {engLabel}: {sectionLabel}
                  </h3>
                  <div className="grid grid-cols-2 gap-4">
                    {([12, 10] as const).map((d) => {
                      const live = benchLive.get(`${eng}:${d}`);
                      const last = benchHistory[0]?.results.find(
                        (r) => r.engine === eng && r.digits === d,
                      );
                      return (
                        <div key={d} className="rounded-2xl bg-card p-5 shadow">
                          <p className="text-xs text-sub">
                            方式{d === 12 ? "B" : "A"}（{d}桁{" "}
                            {d === 12 ? "SHA-1" : "DES"}）
                            {benchRunning && live
                              ? "・計測中"
                              : benchRunning
                                ? "・待機中"
                                : ""}
                          </p>
                          <p className="mt-1 text-4xl font-bold tabular-nums text-accent">
                            {live && benchRunning
                              ? fmtSpeed(live.rate)
                              : last
                                ? fmtSpeed(last.avgSpeed)
                                : "—"}
                          </p>
                          <p className="mt-2 font-mono text-xs text-sub">
                            {live && benchRunning
                              ? `試行 ${fmtCount(live.counters)} 回 / ${live.elapsedSecs.toFixed(2)} 秒`
                              : last
                                ? `試行 ${fmtCount(last.counters)} 回 / ${last.elapsedSecs.toFixed(2)} 秒${last.cancelled ? "（中止）" : ""}`
                                : "まだ計測していません"}
                          </p>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}

            {benchHistory.length > 0 && (
              <div className="rounded-2xl bg-card p-4 shadow">
                <h2 className="mb-2 text-sm font-semibold text-sub">
                  履歴（直近5件）
                </h2>
                <table className="w-full text-left font-mono text-xs">
                  <thead>
                    <tr className="text-sub">
                      <th className="py-1 pr-2 font-normal">日時</th>
                      <th className="py-1 pr-2 font-normal">GPU 方式B</th>
                      <th className="py-1 pr-2 font-normal">GPU 方式A</th>
                      <th className="py-1 pr-2 font-normal">CPU 方式B</th>
                      <th className="py-1 font-normal">CPU 方式A</th>
                    </tr>
                  </thead>
                  <tbody>
                    {benchHistory.map((run, i) => (
                      <tr key={i} className="border-t border-line/60">
                        <td className="py-1 pr-2 tabular-nums">
                          {run.at}
                          {run.cancelled ? "（中止）" : ""}
                        </td>
                        {(
                          [
                            ["gpu", 12],
                            ["gpu", 10],
                            ["cpu", 12],
                            ["cpu", 10],
                          ] as const
                        ).map(([e, d]) => (
                          <td key={`${e}:${d}`} className="py-1 pr-2 tabular-nums">
                            {fmtSpeed(
                              run.results.find(
                                (r) => r.engine === e && r.digits === d,
                              )?.avgSpeed ?? 0,
                            )}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        ) : (
          <>
            {/* speed + stats */}
            <div className="grid grid-cols-3 gap-4">
          <div className="col-span-1 rounded-2xl bg-card p-5 shadow">
            <p className="text-xs text-sub">瞬間速度（直近5秒平均）</p>
            <p className="mt-1 text-4xl font-bold tabular-nums text-accent">
              {progress ? fmtSpeed(progress.instantSpeed) : "—"}
            </p>
            <div className="mt-3 flex gap-4 text-sm">
              <span>
                <span className="text-sub">平均 </span>
                <span className="font-mono">
                  {progress ? fmtSpeed(progress.avgSpeed) : "—"}
                </span>
              </span>
              <span>
                <span className="text-sub">最大 </span>
                <span className="font-mono">
                  {progress ? fmtSpeed(progress.peakSpeed) : "—"}
                </span>
              </span>
            </div>
          </div>
          <div className="rounded-2xl bg-card p-5 shadow">
            <p className="text-xs text-sub">試行回数 / ヒット</p>
            <p className="mt-1 font-mono text-2xl font-semibold tabular-nums">
              {progress ? fmtCount(progress.totalTrials) : info ? fmtCount(info.totalTrials) : "0"}
            </p>
            <p className="mt-1 text-sm">
              ヒット{" "}
              <span className="font-mono font-semibold text-accent">
                {progress ? progress.totalHits : hits.length}
              </span>{" "}
              件
            </p>
            <p className="mt-1 font-mono text-xs text-sub">
              次カウンタ {progress ? fmtCount(progress.nextCounter) : "—"}
            </p>
          </div>
          <div className="rounded-2xl bg-card p-5 shadow">
            <p className="text-xs text-sub">経過時間 / ETA（平均速度ベース）</p>
            <p className="mt-1 font-mono text-2xl font-semibold tabular-nums">
              {progress ? fmtDuration(progress.elapsedSecs) : "—"}
            </p>
            <p className="mt-1 text-sm">
              残り{" "}
              <span className="font-mono">
                {progress?.progressRatio != null
                  ? fmtDuration(progress.etaSecs)
                  : "—（上限未設定）"}
              </span>
            </p>
          </div>
        </div>

        <div className="rounded-2xl bg-card p-4 shadow">
          <div className="h-3 w-full overflow-hidden rounded-full bg-card2">
            <div
              className="h-full rounded-full bg-accent transition-all duration-500"
              style={{ width: `${Math.max(ratio * 100, progress ? 0.4 : 0)}%` }}
            />
          </div>
          <p className="mt-1.5 text-xs text-sub">{ratioLabel}</p>
        </div>

        {/* targets + hits */}
        <div className="grid min-h-0 flex-1 grid-cols-2 gap-4">
          <div className="flex min-h-0 flex-col rounded-2xl bg-card p-4 shadow">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-sub">
                ターゲット（1行1パターン、最大16件）
              </h2>
              <button
                onClick={addRow}
                disabled={running || rows.length >= 16}
                className="rounded-lg bg-card2 px-2 py-1 text-xs hover:bg-line/40 disabled:opacity-40"
              >
                ＋ 行を追加
              </button>
            </div>
            <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto pr-1">
              {rows.map((row, i) => {
                const k = activeRowIdx.indexOf(i);
                const rep = k >= 0 ? reports.get(k) : undefined;
                return (
                  <div key={i} className="rounded-xl bg-card2 p-2.5">
                    <div className="flex items-center gap-2">
                      <input
                        value={row}
                        disabled={running}
                        onChange={(e) => setRow(i, e.target.value)}
                        onPaste={(e) => {
                          const text = e.clipboardData.getData("text");
                          if (pasteRows(i, text)) e.preventDefault();
                        }}
                        placeholder="例: ^ABC / ABC$ / [Aa]BC"
                        spellCheck={false}
                        className={`min-w-0 flex-1 rounded-lg border bg-card px-2 py-1.5 font-mono text-sm text-main outline-none ${
                          rep && !rep.ok ? "border-danger" : "border-line focus:border-accent"
                        } disabled:opacity-60`}
                      />
                      <button
                        onClick={() => removeRow(i)}
                        disabled={running}
                        className="rounded-lg px-2 py-1 text-xs text-sub hover:bg-line/40 disabled:opacity-40"
                      >
                        削除
                      </button>
                    </div>
                    {rep && rep.ok && (
                      <p className="mt-1.5 flex flex-wrap items-baseline gap-x-3 font-mono text-xs">
                        <span className="text-accent">{rep.preview}</span>
                        <span className="text-sub">
                          期待試行回数 {fmtTrials(rep.expectedTrials)}
                        </span>
                      </p>
                    )}
                    {rep && rep.ok &&
                      rep.warnings.map((w, wi) => (
                        <p key={wi} className="mt-1 text-xs text-warn">
                          {w}
                        </p>
                      ))}
                    {rep && !rep.ok && (
                      <p className="mt-1 text-xs text-danger">{rep.error}</p>
                    )}
                  </div>
                );
              })}
            </div>
            <p className="mt-2 text-xs text-sub">
              記法: そのまま書くと部分一致 / ^先頭一致 / $末尾一致 / [Aa]
              文字クラス。エラーがある間は開始できません。
            </p>
          </div>

          <div className="flex min-h-0 flex-col rounded-2xl bg-card p-4 shadow">
            <h2 className="mb-2 text-sm font-semibold text-sub">
              ヒット一覧（{hits.length}件・記録順）
            </h2>
            {hits.length > HIT_RENDER_CAP && (
              <p className="mb-2 text-xs text-sub">
                表示は最新{HIT_RENDER_CAP}件のみです。全{hits.length}
                件はセッションフォルダの hits.txt / hits.csv
                に記録されています。
              </p>
            )}
            <div className="min-h-0 flex-1 overflow-y-auto pr-1">
              {hits.length === 0 ? (
                <p className="text-sm text-sub">まだヒットはありません。</p>
              ) : (
                <table className="w-full text-left font-mono text-xs">
                  <thead>
                    <tr className="text-sub">
                      <th className="py-1 pr-2 font-normal">キー</th>
                      <th className="py-1 pr-2 font-normal">トリップ</th>
                      <th className="py-1 pr-2 font-normal">パターン</th>
                      <th className="py-1 font-normal">カウンタ</th>
                    </tr>
                  </thead>
                  <tbody>
                    {hits.slice(-HIT_RENDER_CAP).map((h, i) => (
                      <tr key={i} className="border-t border-line/60">
                        <td className="py-1 pr-2">#{h.key}</td>
                        <td className="py-1 pr-2 text-accent">◆{h.trip}</td>
                        <td className="py-1 pr-2">{h.pattern}</td>
                        <td className="py-1 tabular-nums">{fmtCount(h.counter)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
            </div>
          </>
        )}
      </main>
    </div>
  );
}
