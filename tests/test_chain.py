"""Chain test of the one-step linearisation: progress change predicted by the product of the step Jacobians against the simulator, for small random action changes that keep the event pattern."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
import numpy as np, env_wrap as W, baselines as B, desat
from env_wrap import NJ
from solvers import common, events as E, ms_sqp as MS, tv_lqr as L

def chain(ev, seed, M, eps=1e-6, trials=24, only=None):
    a, _ = B.start_tape(ev, seed); P = W.Problem(ev, seed); s = common.Job(P, a, 1e9); s.a, _ = desat.desaturate(P, s.a); s.refresh(); rng = np.random.default_rng(seed); lo = s.window(M); E.discover(P, s.a, s.n, lo, rng, 5); R = E.Reference(P, s.a, s.n, lo, True)
    St, l, h = MS.linearise(s, R, s.a); O = L.OneStep(P); side = L.sides(P, s.a, lo)[0]; Jc = [O.central(s.a, lo + k) for k in range(len(St))]; ns, N = O.ns, len(St); out = []
    for _ in range(trials):
        b = s.a.copy(); u = np.abs(rng.standard_normal((N, NJ))) * np.where(side[lo:lo + N] == 0, rng.choice((-1, 1), (N, NJ)), side[lo:lo + N]) * eps; b[lo:lo + N] += u.astype(np.float32); u = b[lo:lo + N].astype(float) - s.a[lo:lo + N]
        r = P.rec(4 * N, "prog", "sigB"); P.roll(b, lo, rec=r); q = []
        for Js in ([x[0] for x in St], Jc):
            x = np.zeros(ns); z0 = np.zeros(NJ)
            for t in range(N - 1): x = Js[t] @ np.concatenate([x, u[t - 1] if t > 0 else z0, u[t - 2] if t > 1 else z0, u[t]])
            q.append(St[-1][3][R.kT % 4] @ np.concatenate([x, u[N - 2] if N > 1 else z0, u[N - 3] if N > 2 else z0, u[N - 1]]))
        out.append((bool((r.sigB[:R.kT + 1] == R.sig).all()), r.prog[R.kT] - R.x0, *q))
    return np.array(out, float), float(np.mean([x[4].mean() for x in St])), max(np.abs(x[0][:, :ns]).max() for x in St)
LIMIT = {12: .35, 24: .35}   # largest accepted median relative error; evaluation seeds: data/chain_error.csv. 48 and 96 steps are printed only: the chain FAILS on sprint-2m, seed 201, at 48 steps (error 1.0), so no claim is made beyond 24.
if __name__ == "__main__":
    bad = []
    for ev in sys.argv[1:] or W.EVENTS:
        for M in (12, 24, 48, 96):
            o, use, mx = chain(ev, 201, M); k = o[:, 0] > 0; q = o[k]; e = lambda c: float(np.median(np.abs(q[:, c] - q[:, 1]) / np.abs(q[:, 1]).clip(1e-15))) if len(q) else float("inf"); ok = M not in LIMIT or k.mean() >= .5 and e(2) <= LIMIT[M]; bad += [] if ok else [(ev, M)]
            print(f"{'PASS' if ok and M in LIMIT else 'info' if ok else 'FAIL'} {ev} M{M}: pattern kept {k.mean():.2f}, median relative error event-preserving {e(2):.3f}, central {e(3):.3f} | usable columns {use:.3f}, max|A| {mx:.1e}", flush=True)
    assert not bad, bad
