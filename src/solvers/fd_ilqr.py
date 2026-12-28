"""Standard iLQR on the raw tape: central finite differences (eps 1e-6) through the simulator step, no desaturation, no notion of contact events.
Cost around the current run: -progress at the finish + mu/2 (tracking + input change); Levenberg parameter mu, backtracking line search on the true finish time."""
import numpy as np
from .common import Job, ILQR
from . import tv_lqr as L
from env_wrap import NJ

def solve(P, a0, budget, seed=0, windows=ILQR["windows"], mu0=ILQR["mu0"], R=ILQR["R"], clip=ILQR["clip"], **_):
    s = Job(P, a0, budget); O = L.OneStep(P); q = L.weights(P)[0]; ns = O.ns; nx = len(q); mu = {M: mu0 for M in windows}; e = np.zeros(nx); e[P.freev:P.freev + 3] = P.dir; fail = 0
    while s.left() > 0 and fail < 3 * len(windows) * 4:
        M = windows[s.iters % len(windows)]; s.iters += 1; lo = s.window(M); s.refresh(); Js = []
        for t in range(lo, s.n):
            if s.left() <= 0: break
            Js.append(O.central(s.a, t))
        if len(Js) < s.n - lo: break
        s.act.append(np.mean([np.abs(J[:, -NJ:]).max(0) + (np.abs(Js[k + 1][:, ns:ns + NJ]).max(0) if k + 1 < len(Js) else 0) + (np.abs(Js[k + 2][:, ns + NJ:ns + 2 * NJ]).max(0) if k + 2 < len(Js) else 0) > 1e-7 for k, J in enumerate(Js)]))
        got = False
        for _ in range(6):
            m = mu[M]; vx, V = -e, m * np.diag(q); k, K = np.zeros((len(Js), NJ)), np.zeros((len(Js), NJ, nx)); bad = False
            for t in range(len(Js) - 1, -1, -1):
                A, B = L.augment(Js[t], ns); H = m * R * np.eye(NJ) + B.T @ V @ B
                try: k[t] = -np.linalg.solve(H, B.T @ vx); K[t] = np.linalg.solve(H, B.T @ V @ A)
                except np.linalg.LinAlgError: bad = True; break
                Ac = A - B @ K[t]; vx = Ac.T @ (vx + V @ (B @ k[t])) + m * R * (-K[t].T @ k[t]); V = m * np.diag(q) + m * R * K[t].T @ K[t] + Ac.T @ V @ Ac; V = (V + V.T) / 2
            if not bad and np.isfinite(k).all():
                for al in (1, .5, .25, .1, .03, .01, .003):
                    x = np.zeros((len(Js), nx)); x[1:, ns:ns + NJ] = -al * k[:-1]; x[2:, ns + NJ:] = -al * k[:-2]; b = L.rollout(P, s.a, al * k, K, lo, x, clip=clip)
                    if b is not None and s.take(b): got = True; break
            if got: mu[M] = max(m * .3, 1e-6); break
            mu[M] = min(m * 5, 1e4)
            if s.left() <= 0: break
        fail = 0 if got else fail + 1
    return s.out()
