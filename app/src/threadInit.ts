// Phase 24: the CPU thread slider's initial state, as a pure
// function so the branches can be unit-checked outside the UI
// (same pattern as engineLabel.ts).
//
// The values come from the backend's machine topology —
// physical cores for the initial thread count (the same
// `default_threads()` value the CLI uses), logical processors
// for the slider maximum — never from a constant tuned to one
// machine (the pre-Phase 24 GUI hardcoded the 5700X's 8/16).
// Only when the backend does not answer does the neutral
// fallback below apply; it is a plain placeholder, not a
// measurement of the machine it happens to run on.

export interface ThreadTopology {
  physical: number;
  logical: number;
}

export interface ThreadInit {
  threads: number;
  maxThreads: number;
}

/** Neutral fallback for when the machine topology is unknown. */
export const FALLBACK_THREAD_INIT: ThreadInit = {
  threads: 4,
  maxThreads: 16,
};

export function threadInitFromTopology(
  topo: ThreadTopology | null,
): ThreadInit {
  if (
    topo &&
    Number.isFinite(topo.physical) &&
    Number.isFinite(topo.logical) &&
    topo.physical >= 1 &&
    topo.logical >= 1
  ) {
    const maxThreads = Math.max(topo.logical, topo.physical);
    const threads = Math.min(Math.max(1, topo.physical), maxThreads);
    return { threads, maxThreads };
  }
  return { ...FALLBACK_THREAD_INIT };
}
