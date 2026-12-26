"""Shared bookkeeping: CPU-time budget, best tape, anytime history, tail windows."""
import time
from dataclasses import dataclass, field
import numpy as np

WINDOWS = (24, 48, 96)   # steps before the finish that a gradient step may change; the same for all events and all window-based methods

@dataclass
class Out:
    a: np.ndarray; v: float; hist: list; iters: int; cpu_s: float; rollouts: int; active: float; info: dict = field(default_factory=dict)

class Job:
    """Current best finishing tape with snapshots of its run in P.snaps, plus the clock (process CPU time, all threads)"""
    def __init__(s, P, a0, budget):
        s.P, s.budget, s.t0, s.nr0 = P, budget, time.process_time(), P.nroll; r = P.keep(a0); assert r.ok, r
        s.a, s.v, s.n = np.array(a0[:r.n], dtype=np.float32), r.v, r.n; s.v0 = s.v; s.hist = [(0.0, s.v)]; s.iters = 0; s.act = []; s.info = {}
    def used(s): return time.process_time() - s.t0
    def left(s): return s.budget - s.used()
    def window(s, M): return max(1, s.n - M)
    def rows(s, t0): return 4 * (s.n - t0)
    def take(s, b, force=False):
        """Re-runs b from the reset; adopts it when it finishes earlier (or when forced). Returns True if adopted."""
        r = s.P.roll(b)
        if not r.ok or (r.v >= s.v and not force): return False
        s.a = np.array(b[:r.n] if len(b) >= r.n else np.vstack([b, np.repeat(b[-1:], r.n - len(b), 0)]), dtype=np.float32); s.v, s.n = r.v, r.n; s.P.keep(s.a); s.hist.append((s.used(), s.v)); return True
    def refresh(s): s.P.keep(s.a)
    def out(s): return Out(s.a, s.v, s.hist, s.iters, s.used(), s.P.nroll - s.nr0, float(np.mean(s.act)) if s.act else float("nan"), s.info)

def score(P, r):
    """search objective in ticks: finish time, or a penalty that falls with the distance covered"""
    return r.v if r.ok else 1e4 + 1e3 * (P.len - r.prog)
