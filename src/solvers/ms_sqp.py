"""One-step multiple-shooting event SQP: every control step is linearised on its own (state + delay ring) with differences that keep its event pattern, on the
desaturated tape (one-sided at the servo limits). The subproblem maximises the progress at the finish substep; events enter as rows with a hinge (crossing a
contact cliff is priced, not forbidden); the step is applied through a closed-loop roll-out with time-varying feedback. Facet rows of the wheel meshes are dropped.
sub="qp" (default): quadratic step cost, solved by Riccati recursions with an active set for hinge rows and action limits; its gains close the loop.
sub="lp": the same linearisation as a sparse LP (HiGHS) with a trust box; separate LQR gains close the loop."""
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
from .common import Job, WINDOWS, DEFT, FDMS
from . import events as E, tv_lqr as L
from env_wrap import NJ, P_
import desat

def linearise(s, R, a, exact=True):
    P, lo, tl = s.P, R.lo, R.lo + R.kT // 4 + 1; O = L.OneStep(P); side, l, h = L.sides(P, a, lo); out = []; nf, npair = len(P.fgeoms), len(P.pairs)
    for t in range(lo, tl):
        if s.left() <= 0: return None
        o = 4 * (t - lo); q = E.C.c_void_p(R._l + 4 * o * nf), E.C.c_void_p(R._p + o * npair * E.C.sizeof(E.Pair2)) if R._p else None; out.append(event(O, a, t, np.stack([side[t - 1], side[t - 2], side[t]]), exact, *q))
    B = np.array([J[:, -3 * NJ:] for J, *_ in out]); n = len(out); eff = np.zeros((n, NJ), bool)
    for k, c in ((0, 2), (1, 0), (2, 1)): eff[:n - k] |= np.abs(B[k:, :, c * NJ:(c + 1) * NJ]).max(1) > 1e-7
    s.act.append(float(eff.mean())); s.info.setdefault("state_cols", []).append(float(np.mean([x[4][:O.ns].mean() for x in out]))); return out, l, h

def event(O, a, t, side, exact, low0, p2):
    P = O.P; rec = P.rec
    def r(n, *w, **k): x = rec(n, *w); x.r.low0 = low0; x.r.p2 = p2; return x
    P.rec = r
    try: return O.event(a, t, side, exact, None, None)
    finally: del P.rec

def solve(P, a0, budget, seed=0, sub="qp", **k): return (solve_qp if sub == "qp" else solve_lp)(P, a0, budget, seed, **k)

def solve_lp(P, a0, budget, seed=0, bk=1e-9, windows=WINDOWS, exact=True, **_):
    s = Job(P, a0, budget); rng = np.random.default_rng([4, seed]); D = {M: 3e-2 for M in windows}; price = 1.0; stuck = 0; b, i = desat.desaturate(P, s.a); s.a = np.array(b); s.info.update(fallbacks=int(i["fallback"]), log=[], lp_s=[]); s.refresh(); hinge = bk > 1e-7
    E.discover(P, s.a, s.n, s.window(max(windows)), rng); ns = 2 * P.m.nv; tires = {g for g in range(P.ncourse0) if "tire" in P.geom_name[g]}
    while s.left() > 0 and stuck < 4 * len(windows):
        M = windows[s.iters % len(windows)]; s.iters += 1; lo = s.window(M); s.refresh(); R = E.Reference(P, s.a, s.n, lo, exact); o = linearise(s, R, s.a, exact)
        if o is None: break
        St, l, h = o; N = len(St); Js = [x[0] for x in St]; K = L.lqr(P, Js); keep = np.ones(len(R.ir), bool)
        for g in tires & set(P.fgeoms): c = 2 * P.nlim + 3 * P.fgeoms.index(g); keep &= ~np.isin(R.ic, (c + 1, c + 2))
        ir, ic, sg = R.ir[keep], R.ic[keep], R.s[keep]; m = R.m0[ir, ic] * sg; hard, want, open_ = E.backoff(R, bk, 1e-9); want = np.maximum(want, 1e-9)[keep]; nr = len(ir); w0 = R.watched()
        X = lambda t: ns * (t - 1); U = lambda t: ns * N + NJ * t; nv = ns * N + NJ * N                       # variables: x_1..x_N, u_0..u_{N-1}; step index relative to lo
        def place(Z, t):                                                                                         # rows Z [k, nz] on (x_t, u_{t-1}, u_{t-2}, u_t)
            r = [sp.csr_matrix(Z[:, ns + 2 * NJ:])]; p = [U(t)]
            if t > 0: r += [sp.csr_matrix(Z[:, :ns]), sp.csr_matrix(Z[:, ns:ns + NJ])]; p += [X(t), U(t - 1)]
            if t > 1: r += [sp.csr_matrix(Z[:, ns + NJ:ns + 2 * NJ])]; p += [U(t - 2)]
            r = [x.tocoo() for x in r]; return sp.csr_matrix((np.concatenate([x.data for x in r]), (np.concatenate([x.row for x in r]), np.concatenate([x.col + q for x, q in zip(r, p)]))), (len(Z), nv))
        T = N - 1; Aeq = [sp.csr_matrix((np.ones(ns), (np.arange(ns), X(t + 1) + np.arange(ns))), (ns, nv)) - place(np.where(np.abs(Js[t]) > 1e-9, Js[t], 0), t) for t in range(T)]; Aeq = sp.vstack(Aeq) if Aeq else None
        g = np.asarray(place(St[T][3][R.kT % 4][None], T).todense()).ravel(); Ev = [place(St[t][2][ir[ir // 4 == t] % 4, ic[ir // 4 == t]], t) for t in range(N)]; Ev = sp.diags(sg) @ sp.vstack(Ev).tocsr()
        if len(w0):                                                                                              # red light: stay within the tolerance of the marked point
            F = []; pm = E.P_mark(P, lo); f = P.freeq
            for z, gs in enumerate(w0):
                t, tm = gs + 1 + P.NS - lo, R.markof[gs] + 1 + P.NS - lo; p = R.r.qpos[4 * t, f:f + 2]; q = R.r.qpos[4 * tm, f:f + 2] if tm >= 0 else pm; e = (p - q) / max(np.hypot(*(p - q)), 1e-9); v = sp.lil_matrix((1, nv)); v[0, X(t) + P.freev:X(t) + P.freev + 2] = -e
                if tm > 0: v[0, X(tm) + P.freev:X(tm) + P.freev + 2] = e
                F.append(v.tocsr())
            Ev = sp.vstack([Ev, *F]).tocsr(); m = np.concatenate([m, R.li0]); want = np.concatenate([want, np.full(len(w0), 1e-3)]); nr += len(w0)
        rs = np.maximum(np.abs(Ev).max(1).toarray().ravel(), 1e-9); vio = E.violation(R, R.m0, bk); got = False
        for _try in range(5):
            if s.left() <= 0: break
            d = D[M]; lu, uu = np.maximum(l[lo:lo + N], -d).clip(max=0), np.minimum(h[lo:lo + N], d).clip(min=0); xb = np.concatenate([np.full(P.m.nv, 10 * d), np.full(P.m.nv, 200 * d)]); near = m - rs * 20 * d < want
            Q = sp.diags(1 / rs[near]) @ Ev[near]; c = np.concatenate([-g, price * rs[near]]); q = near.sum(); t0 = s.used()
            z = linprog(c * 1e2, A_ub=sp.hstack([-Q, -sp.eye(q)]).tocsc(), b_ub=((m - np.minimum(want, np.maximum(m, want if hinge else -np.inf))) / rs)[near], A_eq=sp.hstack([Aeq, sp.csr_matrix((Aeq.shape[0], q))]).tocsc() if Aeq is not None else None, b_eq=np.zeros(Aeq.shape[0]) if Aeq is not None else None,
                        bounds=np.r_[np.c_[-np.tile(xb, N), np.tile(xb, N)], np.c_[lu.ravel(), uu.ravel()], np.c_[np.zeros(q), np.full(q, np.inf)]], method="highs-ipm", options=dict(time_limit=20)); s.info["lp_s"].append(s.used() - t0)
            if z.x is None: D[M] *= .3; s.info["log"].append((round(s.used(), 1), M, d, "lp", z.status)); continue
            u = z.x[ns * N:nv].reshape(N, NJ); x = np.zeros((N, ns + 2 * NJ)); x[1:, :ns] = z.x[:ns * (N - 1)].reshape(N - 1, ns); pred = float(g @ z.x[:nv]); best = None
            for al in (1, .5, .25, .1, .03):
                b = L.rollout(P, s.a, al * u, K, lo, al * x)
                if b is None: continue
                rec = P.rec(4 * N, "marg", "prog"); r = P.roll(b, lo, rec=rec)
                if not r.ok: continue
                gain = (s.v - r.v) * R.dx; vi = E.violation(R, rec.marg, bk) if hinge else 0.; val = gain - E.RHO * (vi - vio)
                if (val > 1e-9 if hinge else r.v < s.v) and (best is None or val > best[0]): best = (val, b, al, vi)
                elif best is not None: break
            s.info["log"].append((round(s.used(), 1), M, round(d, 5), round(price, 3), round(pred, 5), best and (round(best[0], 5), best[2])))
            if best is None: D[M] *= .3; price = min(price * 2, 30); continue
            s.take(best[1], force=hinge); D[M] = min(d * (2 if best[2] == 1 else 1 if best[2] >= .25 else .4), .5); price = max(price * (.6 if best[2] == 1 else 1), .02); got = True
            if hinge: s.info["violation"] = best[3]
            break
        stuck = 0 if got else stuck + 1; D[M] = max(D[M], 1e-5)
        if got: b, i = desat.desaturate(P, s.a); s.info["fallbacks"] += int(i["fallback"]); s.a = np.array(b)
    s.info["state_cols"] = float(np.mean(s.info.get("state_cols", [np.nan]))); s.info["lp_s"] = float(np.mean(s.info["lp_s"] or [np.nan])); return s.out()

def riccati(P, Js, G, kl, C, m, want, rho, mu, l, h, passes=6, R=None):
    """min -G z_T + mu/2 (x'Qx + R |u|^2) + rho/2 |max(0, want - m - C z)|^2 over the linearised steps, u within [l, h]. C[t]: rows on z = (x, u[t-1], u[t-2], u[t]).
    Active-set passes: rows and limits that the last solution violates are switched on. -> k, K, predicted deviations"""
    q, R0 = L.weights(P); R = R0 if R is None else R; ns = 2 * P.m.nv; nx = len(q); N = len(Js); AB = [L.augment(J, ns) for J in Js]; act = [np.zeros(len(x), bool) for x in m]; pin = np.zeros((N, NJ), int)
    for it in range(passes):
        vx, V = np.zeros(nx), np.zeros((nx, nx)); k, K = np.zeros((N, NJ)), np.zeros((N, NJ, nx))
        for t in range(N - 1, -1, -1):
            A, B = AB[t]; VA, VB = V @ A, V @ B; Qxx = mu * np.diag(q) + A.T @ VA; Qux = B.T @ VA; Quu = mu * R * np.eye(NJ) + B.T @ VB; qx, qu = A.T @ vx, B.T @ vx
            if t == N - 1: qx = qx - G[:nx]; qu = qu - G[nx:]; Qxx = Qxx + mu * 2 * np.diag(q)
            if rho > 0 and act[t].any(): c = C[t][act[t]]; w = rho * (want[t] - m[t])[act[t]]; cx, cu = c[:, :nx], c[:, nx:]; Qxx = Qxx + rho * cx.T @ cx; Qux = Qux + rho * cu.T @ cx; Quu = Quu + rho * cu.T @ cu; qx = qx - cx.T @ w; qu = qu - cu.T @ w
            p = pin[t] != 0; f = ~p; k[t, p] = np.where(pin[t] > 0, h[t], l[t])[p]
            if f.any(): F = Quu[np.ix_(f, f)]; k[t, f] = -np.linalg.solve(F, qu[f] + Quu[np.ix_(f, p)] @ k[t, p]); K[t, f] = np.linalg.solve(F, Qux[f])
            Kt = K[t]; vx = qx - Kt.T @ qu + Qux.T @ k[t] - Kt.T @ (Quu @ k[t]); V = Qxx - Kt.T @ Qux - Qux.T @ Kt + Kt.T @ Quu @ Kt; V = (V + V.T) / 2
        x, X, new = np.zeros(nx), np.zeros((N, nx)), 0
        for t in range(N):
            X[t] = x; u = k[t] - K[t] @ x; v = m[t] + C[t] @ np.concatenate([x, u]) < want[t] if rho > 0 else act[t]; new += (v & ~act[t]).sum(); act[t] = act[t] | v; o = np.where(u > h[t] + 1e-9, 1, np.where(u < l[t] - 1e-9, -1, 0)); o[pin[t] != 0] = 0; new += (o != 0).sum(); pin[t] += o; x = AB[t][0] @ x + AB[t][1] @ u
        if not new: break
    return k, K, X

def solve_qp(P, a0, budget, seed=0, bk=1e-9, windows=DEFT["windows"], exact=True, desaturated=True, events=True, mu0=DEFT["mu0"], R=DEFT["R"], box=DEFT["box"], clip=DEFT["clip"], **_):
    Rw = R                                                                     # input weight; R is the reference run below
    s = Job(P, a0, budget); rng = np.random.default_rng([4, seed]); Mu = {M: mu0 for M in windows}; stuck = 0; s.info.update(fallbacks=0, log=[], rho=[]); hinge = bk > 1e-7; ns = 2 * P.m.nv; nx = ns + 2 * NJ
    def clean():
        if desaturated: b, i = desat.desaturate(P, s.a); s.info["fallbacks"] += int(i["fallback"]); s.a = np.array(b)
    clean(); s.refresh(); E.discover(P, s.a, s.n, s.window(max(windows)), rng); tires = {g for g in range(P.ncourse0) if "tire" in P.geom_name[g]}
    while s.left() > 0 and stuck < 12 * len(windows):
        M = windows[s.iters % len(windows)]; s.iters += 1; lo = s.window(M); s.refresh(); R = E.Reference(P, s.a, s.n, lo, exact); o = linearise(s, R, s.a, exact)
        if o is None: break
        St, l, h = o; N = len(St); keep = np.ones(len(R.ir), bool); l, h = l[lo:lo + N].clip(-box, 0), h[lo:lo + N].clip(0, box)
        for g in tires & set(P.fgeoms): c = 2 * P.nlim + 3 * P.fgeoms.index(g); keep &= ~np.isin(R.ic, (c + 1, c + 2))
        ir, ic, sg = R.ir[keep], R.ic[keep], R.s[keep]; mm = R.m0[ir, ic] * sg; want = np.maximum(E.backoff(R, bk, 1e-9)[1][keep], np.minimum(1e-5, .5 * mm)); tt = ir // 4
        C = [sg[tt == t][:, None] * St[t][2][ir[tt == t] % 4, ic[tt == t]] for t in range(N)]; ms = [mm[tt == t] for t in range(N)]; ws = [want[tt == t] for t in range(N)]
        for z, gs in enumerate(R.watched()):                                 # red light: distance to the marked point (the mark itself is kept fixed)
            t = gs + 1 + P.NS - lo; tm = R.markof[gs] + 1 + P.NS - lo; p = R.r.qpos[4 * t, P.freeq:P.freeq + 2]; q_ = R.r.qpos[4 * tm, P.freeq:P.freeq + 2] if tm >= 0 else E.P_mark(P, lo); e = (p - q_) / max(np.hypot(*(p - q_)), 1e-9)
            r = np.zeros((1, nx + NJ)); r[0, P.freev:P.freev + 2] = -e; C[t] = np.vstack([C[t], r]); ms[t] = np.append(ms[t], R.li0[z]); ws[t] = np.append(ws[t], 2e-3)
        G = St[N - 1][3][R.kT % 4]; Js = [x[0] for x in St]; vio = E.violation(R, R.m0, bk); best = None
        for _try in range(4):                                                  # grid over step cost and hinge weight (0 = events ignored); the simulator decides
            for mu in (Mu[M], Mu[M] * 6, Mu[M] / 6) if _try == 0 else (Mu[M],):
                for rho in (0.0, 1e2, 1e4) if events else (0.0,):
                    if s.left() <= 0: break
                    try: k, K, X = riccati(P, Js, G, None, C, ms, ws, rho, mu, l, h, 4, Rw)
                    except np.linalg.LinAlgError: continue
                    if not np.isfinite(k).all(): continue
                    prev = -1.0
                    for al in (1, .5, .25, .1, .03, .01):
                        x = np.zeros((N, nx)); x[1:, ns:ns + NJ] = -al * k[:-1]; x[2:, ns + NJ:] = -al * k[:-2]; b = L.rollout(P, s.a, al * k, K, lo, x, clip=clip)
                        if b is None: continue
                        rec = P.rec(4 * N, "marg") if hinge else None; r = P.roll(b, lo, rec=rec)
                        if not r.ok: continue
                        val = (s.v - r.v) * R.dx; vi = E.violation(R, rec.marg, bk) if hinge else 0.0; val -= E.RHO * (vi - vio)
                        if val > 1e-9 and (best is None or val > best[0]): best = (val, b, al, vi, rho, mu)
                        if 1e-9 < val < prev: break
                        prev = val
            if best is not None: Mu[M] = float(np.clip(best[5], 1e-6, 1e4)); break
            Mu[M] = min(Mu[M] * 36, 1e4)
        s.info["log"].append((round(s.used(), 1), M, float(f"{Mu[M]:.2g}"), best and (float(f"{best[0]:.3g}"), best[2], best[4]))); stuck = 0 if best else stuck + 1
        if best is None: continue
        s.take(best[1], force=hinge); s.info["rho"].append(best[4]); clean()
        if hinge: s.info["violation"] = best[3]
    s.info["state_cols"] = float(np.mean(s.info.get("state_cols", [np.nan]))); s.info["rho"] = float(np.mean(np.array(s.info["rho"]) > 0)) if s.info["rho"] else float("nan"); return s.out()

def solve_fd(P, a0, budget, seed=0, windows=FDMS["windows"], mu0=FDMS["mu0"], R=FDMS["R"], box=FDMS["box"], clip=FDMS["clip"], **_):
    """fd_ms, the control for the solver structure: the loop, windows, riccati subproblem, mu grid, closed-loop line search and selection of solve_qp, but plain central differences on the raw tape,
    no desaturation, no event or traffic-light rows (rho = 0 only) and a fixed action box of +-`box` rad. Runs that break a rule are rejected by the simulator alone, as in fd_ilqr."""
    s = Job(P, a0, budget); O = L.OneStep(P); Mu = {M: mu0 for M in windows}; stuck = 0; ns = 2 * P.m.nv; nx = ns + 2 * NJ; s.info.update(fallbacks=0, log=[], rho=0.0)
    while s.left() > 0 and stuck < 12 * len(windows):
        M = windows[s.iters % len(windows)]; s.iters += 1; lo = s.window(M); s.refresh(); N = s.n - lo; kT = int(np.floor(s.v - 1e-12)); Js = []
        rec = P.rec(4 * N, "prog"); P.roll(s.a, lo, rec=rec); k = kT + 4 * P.NS - 4 * lo; dx = rec.prog[k] - rec.prog[k - 1]     # metres per tick at the finish line, as in solve_qp
        for t in range(lo, s.n):
            if s.left() <= 0: break
            if t == s.n - 1: J, G = O.central(s.a, t, sub=kT % 4); Js.append(J)
            else: Js.append(O.central(s.a, t))
        if len(Js) < N: break
        eff = np.zeros((N, NJ), bool); B = np.array([J[:, -3 * NJ:] for J in Js])
        for q, c in ((0, 2), (1, 0), (2, 1)): eff[:N - q] |= np.abs(B[q:, :, c * NJ:(c + 1) * NJ]).max(1) > 1e-7
        s.act.append(float(eff.mean())); C, ms = [np.zeros((0, nx + NJ))] * N, [np.zeros(0)] * N; l, h = np.full((N, NJ), -box), np.full((N, NJ), box); best = None
        for _try in range(4):
            for mu in (Mu[M], Mu[M] * 6, Mu[M] / 6) if _try == 0 else (Mu[M],):
                if s.left() <= 0: break
                try: k, K, X = riccati(P, Js, G, None, C, ms, ms, 0.0, mu, l, h, 4, R)
                except np.linalg.LinAlgError: continue
                if not np.isfinite(k).all(): continue
                prev = -1.0
                for al in (1, .5, .25, .1, .03, .01):
                    x = np.zeros((N, nx)); x[1:, ns:ns + NJ] = -al * k[:-1]; x[2:, ns + NJ:] = -al * k[:-2]; b = L.rollout(P, s.a, al * k, K, lo, x, clip=clip)
                    if b is None: continue
                    r = P.roll(b, lo)
                    if not r.ok: continue
                    val = (s.v - r.v) * dx
                    if val > 1e-9 and (best is None or val > best[0]): best = (val, b, al, mu)
                    if 1e-9 < val < prev: break
                    prev = val
            if best is not None: Mu[M] = float(np.clip(best[3], 1e-6, 1e4)); break
            Mu[M] = min(Mu[M] * 36, 1e4)
        s.info["log"].append((round(s.used(), 1), M, float(f"{Mu[M]:.2g}"), best and (float(f"{best[0]:.3g}"), best[2]))); stuck = 0 if best else stuck + 1
        if best is not None: s.take(best[1])
    return s.out()
