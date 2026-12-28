"""Figure 2: speed against robustness. The event SQP is run with a required clearance bk; the resulting tapes are then disturbed (action noise, other servo delays) and replayed
open loop and with the time-varying LQR of the nominal run.   run_fig2_robustness.py solve <workers> [budget_s] | test <workers> | plot"""
import sys
from common_run import *
from solvers.common import UNTUNED
BK = (1e-9, 1e-5, 1e-4, 5e-4, 2e-3); SIG = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2); EVENTS = ("sprint-2m", "roller-sprint-2m"); DRAWS = 10; tag = lambda b: f"bk{b:.0e}"

def gains(P, a, n):
    from solvers import tv_lqr as L
    P.set_events([], []); O = L.OneStep(P); side = L.sides(P, a, 1)[0]; Js = [O.event(a, t, np.stack([side[t - 1], side[t - 2] if t > 1 else side[0] * 0, side[t]]), True, None, None)[0] for t in range(1, n)]; return L.lqr(P, Js)

def test(event, seed, name, path):
    """rows (event, seed, tape, disturbance, level, draw, controller, status, loss in ticks)"""
    import env_wrap as W, baselines as B, desat
    from solvers import tv_lqr as L
    out = []
    if path is None: a, info = B.start_tape(event, seed)
    else: a = np.load(path)["a"]
    P = W.Problem(event, seed); r0 = P.roll(a); a, _ = desat.desaturate(P, a[:r0.n]); P.keep(a); n = r0.n; K = gains(P, a, n); nx = K.shape[2]; ns = 2 * P.m.nv; rng = np.random.default_rng([21, seed])
    def both(Q, noise, d, lv, k):
        b = a + noise.astype(np.float32); x = np.zeros((n - 1, nx)); x[1:, ns:ns + 14] = -noise[1:-1]; x[2:, ns + 14:] = -noise[1:-2]
        c = L.rollout(P, b, None, K, 1, x) if Q is P else fb(Q, b, x)
        for ctrl, y in (("open", b), ("tvlqr", c)): r = Q.roll(y) if y is not None else None; out.append((event, seed, name, d, lv, k, ctrl, r.status if r else "nan", r.v - r0.v if r and r.ok else None))
    def fb(Q, b, x):                                                                      # feedback around the nominal states, simulated with the other delay sequence
        m, d, c = P.ma, P.da, P.c; P.c = Q.c
        try: return L.rollout(P, b, None, K, 1, x, frm=Q.snaps[1], ref=P.snaps)
        finally: P.c = c
    for lv in SIG:
        for k in range(DRAWS): e = lv * rng.standard_normal(a.shape); e[0] = 0; both(P, e, "noise", lv, k)
    for k in range(DRAWS): Q = W.Problem(event, seed, lag_seed=k); Q.keep(a); both(Q, np.zeros(a.shape), "lag", 0., k)
    if path is None:                                                                     # reference: the network itself, closed loop, under the same kinds of disturbance
        import arena.actuator as A; f, vx, _ = B.NETS[event]; vx = info["start_vx"]; init = A.Servos.__init__
        for lv in SIG:
            for k in range(DRAWS): st, t, _ = W.record_policy(event, seed, f"{B.ROOT}/{f}", vx, lv, 1000 + k); out.append((event, seed, name, "noise", lv, k, "network", st, t / TICK - r0.v if t else None))
        for k in range(DRAWS):
            def new(s, *q, **z): init(s, *q, **z); s.rng = np.random.default_rng([7919, k, seed])
            A.Servos.__init__ = new
            try: st, t, _ = W.record_policy(event, seed, f"{B.ROOT}/{f}", vx)
            finally: A.Servos.__init__ = init
            out.append((event, seed, name, "lag", 0., k, "network", st, t / TICK - r0.v if t else None))
    return out
def _t(j):
    try: return test(*j)
    except Exception: return traceback.format_exc()
if __name__ == "__main__":
    if sys.argv[1] == "solve":
        bud = float(sys.argv[3]) if len(sys.argv) > 3 else 60.; run("fig2", [dict(key=f"{e}_{s}_{tag(b)}", event=e, seed=s, solver="ms_sqp", budget=bud, bk=b, **UNTUNED) for s in EVAL_SEEDS for e in EVENTS for b in BK[1:]], int(sys.argv[2]))
    elif sys.argv[1] == "test":
        import csv; os.nice(19); J = []
        for e in EVENTS:
            for s in EVAL_SEEDS:
                J += [(e, s, "ppo", None), (e, s, "fd_ilqr", f"{ROOT}/data/raw/mechanism_ref/{e}_{s}_fd_ilqr.npz")] + [(e, s, tag(b), f"{ROOT}/data/raw/" + (f"mechanism_ref/{e}_{s}_ms_sqp.npz" if b == BK[0] else f"fig2/{e}_{s}_{tag(b)}.npz")) for b in BK]
        with ProcessPoolExecutor(int(sys.argv[2])) as ex: R = list(ex.map(_t, J))
        bad = [r for r in R if isinstance(r, str)]; print("errors", len(bad), *bad[:2])
        with open(f"{ROOT}/data/fig2_tests.csv", "w", newline="") as f: w = csv.writer(f); w.writerow("event seed tape disturbance level draw controller status loss_ticks".split()); w.writerows(x for r in R if not isinstance(r, str) for x in r)
    else: import plot_fig2; plot_fig2.main()
