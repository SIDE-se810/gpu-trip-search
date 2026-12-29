// Phase 23: the header's engine/device label, as a pure
// function so the branches can be unit-checked outside the UI.
//
// The GPU branch must never invent a model name (the pre-Phase
// 23 header hardcoded one and showed it on every machine). It
// renders the real OpenCL device name once the backend has
// answered, a neutral placeholder while the answer is in
// flight, and a generic GPU label when no device answered.

export type GpuNameState =
  | { status: "loading" }
  | { status: "ready"; name: string }
  | { status: "unavailable" };

export function headerEngineLabel(
  engine: "gpu" | "cpu",
  threads: number,
  gpu: GpuNameState,
): string {
  if (engine === "cpu") {
    return `CPU / ${threads}スレッド`;
  }
  switch (gpu.status) {
    case "ready":
      return `${gpu.name} / OpenCL / GPU`;
    case "loading":
      return "デバイス読込中…";
    case "unavailable":
      return "GPU / OpenCL";
  }
}
