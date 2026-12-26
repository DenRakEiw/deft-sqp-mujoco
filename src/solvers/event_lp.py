"""Single-shooting event-manifold LP: maximise the progress at the substep of the finish while every contact and joint stop keeps its state.
Each column is a one-sided difference through the exact simulator from the changed step to the finish, taken with the largest step that keeps the event pattern.
exact=False: only on/off of contact pairs and stops is known. exact=True: also the rules that decide how many contacts a pair gets (ccd_exact).
One Jacobian is used for many steps; after every trial the measured margins correct the linear rows (second-order correction) inside a shrinking box."""
import numpy as np
from scipy.optimize import linprog
from .common import Job, WINDOWS
from . import events as E
from env_wrap import NJ
import desat

def jacobian(s, R, a, only=None):
    """G [2 nu]: d progress / d|step|, J [2 nu, rows], ok [2 nu]; columns alternate + and - direction"""
    P, lo, n = s.P, R.lo, s.n; nu = (n - lo) * NJ; G, J, ok, live = np.zeros(2 * nu), np.zeros((2 * nu, len(R.ir) + len(R.li0)), np.float32), np.zeros(2 * nu, bool), np.zeros(2 * nu, bool)
    order = np.argsort(R.ir, kind="stable"); T = P.targets(a); m0 = R.m0[R.ir, R.ic]; key = "sigB" if R.exact else "sigA"; tl = lo + R.kT // 4 + 1; nr = len(R.ir); first = np.searchsorted(R.ir, 4 * np.arange(n - lo + 1)); assert (np.diff(R.ir) >= 0).all()
    for t in range(lo, tl):
        r, o = R.buffer(t); N = R.kT + 1 - o; q = first[t - lo]; ir, ic = R.ir[q:] - o, R.ic[q:]; sg0 = R.sig[o:]; sg = getattr(r, key)[:N]
        if s.left() <= 0: return None
        for j in range(NJ):
            x = a[t, j]
            for d in (0, 1):
                i = 2 * ((t - lo) * NJ + j) + d
                for eps in (1e-4, 1e-5, 1e-6):
                    y = np.float32(x + (1 - 2 * d) * eps); h = abs(float(y) - float(x))
                    if h == 0: break
                    T[t, j] = P.gpose[j] + float(y); P.roll(None, t, T=T, t1=tl, rec=r)
                    if (sg == sg0).all():
                        G[i] = (r.prog[N - 1] - R.x0) / h; J[i, q:nr] = (r.marg[ir, ic] - m0[q:]) / h; ok[i] = True; live[i] = np.abs(r.prog[N - 1] - R.x0) > 0
                        if len(R.li0): J[i, nr:] = (R.light(r.qpos, N - 1, o) - R.li0) / h
                        break
            T[t, j] = P.gpose[j] + float(x)
    for i in range(0, 2 * nu, 2):
        for p, q in ((i, i + 1), (i + 1, i)):
            if not ok[p] and ok[q]: G[p], J[p] = -G[q], -J[q]
    use = ok[0::2] | ok[1::2]; k = (tl - lo) * NJ; s.act.append(float((live[0::2] | live[1::2])[:k].mean())); s.info.setdefault("no_side", []).append(float((~use)[:k].mean())); return G, J, np.repeat(use, 2)

def lp(g, A, m, want, L, U, bkhinge):
    """max g d  s.t.  A d + m >= 0 (hard rows), A d + m + slack >= want (hinge rows, price RHO), L <= d <= U"""
    Ap = np.minimum(A * L, A * U).sum(1); hard = Ap + m < 0; soft = bkhinge & (Ap + m < want); H = np.flatnonzero(hard); S = np.flatnonzero(soft); nz = len(S)
    A_ub = np.vstack([np.hstack([-A[H], np.zeros((len(H), nz))]), np.hstack([-A[S], -np.eye(nz)])]) if len(H) + nz else None; b = np.concatenate([m[H], (m - want)[S]]) if len(H) + nz else None
    r = linprog(np.concatenate([-g, np.full(nz, E.RHO)]) * 1e3, A_ub=A_ub, b_ub=b, bounds=np.r_[np.c_[L, U], np.c_[np.zeros(nz), np.full(nz, np.inf)]], method="highs", options=dict(primal_feasibility_tolerance=1e-10, time_limit=8))
    return None if r.x is None else r.x[:len(g)]

def solve(P, a0, budget, seed=0, exact=True, bk=1e-9, windows=WINDOWS, corrections=8, **_):
    s = Job(P, a0, budget); rng = np.random.default_rng([3, seed]); D = {M: 3e-3 for M in windows}; stuck = 0; b, i = desat.desaturate(P, s.a); s.a = np.array(b); s.info["fallbacks"] = int(i["fallback"]); s.refresh(); merit0 = None
    E.discover(P, s.a, s.n, s.window(max(windows)), rng); s.info["log"] = []; hinge = bk > 1e-7
    while s.left() > 0 and stuck < 2 * len(windows):
        M = windows[s.iters % len(windows)]; s.iters += 1; lo = s.window(M); s.refresh(); R = E.Reference(P, s.a, s.n, lo, exact); o = jacobian(s, R, s.a)
        if o is None: break
        G, J, free = o; nr = len(R.ir); sc = np.maximum(np.abs(J).max(0), 1e-12) if J.shape[1] else np.ones(0); A = (J * np.concatenate([R.s, np.ones(len(R.li0))])).T / sc[:, None]; a, x0, v0 = s.a.copy(), R.x0, s.v; m = np.concatenate([R.m0[R.ir, R.ic] * R.s, R.li0]); kap = np.zeros(len(m)); steps = fails = 0; vio = E.violation(R, R.m0, bk)
        hard, want, open_ = E.backoff(R, bk, 1e-9); hard = np.concatenate([hard, np.full(len(R.li0), 1e-6)]) / sc; want = np.concatenate([want, np.zeros(len(R.li0))]) / sc; opn = np.concatenate([open_, np.zeros(len(R.li0), bool)]) & hinge; d_ = D[M]; done = False
        while s.left() > 0 and not done:
            mm = m / sc; e = -kap * d_ * d_; back = np.maximum(hard, np.minimum(1e-3 * d_, .5 * np.abs(mm))); dp = None; r = d_; good = None; pred = 0.; seen = {}
            for q in range(corrections):
                L, U = np.zeros(len(G)), d_ * free
                if dp is not None: L, U = np.maximum(0, dp - r), np.minimum(U, dp + r); L = np.minimum(L, U)
                d = lp(G, A, mm + e - back, want - back, L, U, opn)
                if d is None:
                    if dp is None: e *= .3; back *= .3; continue
                    break
                pred = max(pred, float(G @ d)); b = a.copy(); b[lo:s.n] += (d[0::2] - d[1::2]).reshape(-1, NJ).astype(np.float32); w, _o = R.buffer(lo); x = P.roll(b, lo, rec=w); K = R.kT + 1
                
                if x.status == "nan": break
                early = 4 * (x.n - lo) < K                                       # the changed run needs one control step fewer: it ends before the target substep
                sg = (w.sigB if exact else w.sigA)[:K]; bad = np.flatnonzero(sg != R.sig); g_ = (s.v - x.v) * R.dx if x.ok else -1.0; vi = E.violation(R, w.marg, bk); val = g_ - E.RHO * (vi - vio)
                if x.ok and val > 1e-9 and (hinge or x.v < s.v) and (good is None or val > good[0]): good = (val, b, x.v, w.marg[:K].copy(), w.prog[K - 1], len(bad) > 0 or early, R.light(w.qpos, K - 1), vi)
                if early: break
                if not len(bad) and (len(R.li0) == 0 or x.ok): break
                last = bad[0] if len(bad) else K - 1; tr = np.concatenate([w.marg[R.ir, R.ic] * R.s, R.light(w.qpos, K - 1)]) / sc; er = tr - (A @ d + mm); u = np.concatenate([R.ir <= last, np.ones(len(R.li0), bool)]); e[u] = np.where(A[u] @ d + mm[u] > 5 * d_, np.minimum(er[u], 0), er[u])
                neg = u & (tr < 0); back = np.where(neg, np.minimum(np.maximum(back * 1.6, .002 * d_), .05 * d_), back); dp = d; seen[last] = seen.get(last, 0) + 1; r = d_ if seen[last] < 2 else max(r * .6, .02 * d_); kap = np.maximum(kap, np.minimum(np.where(u, np.maximum(-er, 0) / d_**2, 0), .5 / d_))
                if s.left() <= 0: break
            if good is None or good[0] < .05 * pred and d_ > 1e-5:
                fails += 1; d_ *= .35
                if good is None and (d_ < 1e-6 or fails > 8 or steps and fails > 2): done = True
                if good is None: continue
            else: fails = 0
            val, b, v, mg, xk, flip, li, vio = good; steps += 1; ratio = val / max(pred, 1e-12); d_ = min(d_ * (1.7 if ratio > .6 else .7), .3); kap *= .8; a = b; s.info["log"].append((round(s.used(), 1), M, float(d_), float(pred), float(val), bool(flip)))
            if hinge: s.info["violation"] = vio
            old = s.n; s.take(b, force=hinge)
            if flip or s.n != old: done = True
            m = np.concatenate([mg[R.ir, R.ic] * R.s, li]); x0 = xk
            if ratio < .02: done = True
        D[M] = float(np.clip(d_ if steps else 1e-3, 1e-4, .1)); stuck = 0 if steps else stuck + 1
        if steps:
            b, i = desat.desaturate(P, s.a); s.info["fallbacks"] += int(i["fallback"]); s.a = np.array(b)
    s.info["no_side"] = float(np.mean(s.info.get("no_side", [np.nan]))); return s.out()
