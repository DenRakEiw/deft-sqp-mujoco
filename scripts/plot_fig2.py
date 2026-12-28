"""data/fig2_tests.csv -> data/fig2_robustness.csv (summary) and figures/fig2_robustness"""
import csv, json, os
import numpy as np
from style import plt, C, INK, INK2, save
from stats import boot, ms, write
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); BK = ("bk1e-09", "bk1e-05", "bk1e-04", "bk5e-04", "bk2e-03"); LAB = dict(zip(BK, ("1 nm", "10 µm", "0.1 mm", "0.5 mm", "2 mm"))); SEQ = ("#0b3d78", "#1c62b5", "#4a93e6", "#86b8f0", "#bcd8f7"); SIG = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2); NAME = {"sprint-2m": "Sprint", "roller-sprint-2m": "Roller"}
def nominal(e, s, t):
    f = f"{ROOT}/data/raw/" + (f"mechanism_ref/{e}_{s}_{'fd_ilqr' if t in ('ppo', 'fd_ilqr') else 'ms_sqp'}.json" if t in ("ppo", "fd_ilqr", BK[0]) else f"fig2/{e}_{s}_{t}.json"); q = json.load(open(f)); return q["v0"], q["v0"] if t == "ppo" else q["v"], q["info"].get("violation")
def summary():
    T = list(csv.DictReader(open(f"{ROOT}/data/fig2_tests.csv"))); G, out = {}, []
    for r in T: G.setdefault((r["event"], r["tape"], r["disturbance"], float(r["level"]), r["controller"]), {}).setdefault(int(r["seed"]), []).append(float(r["loss_ticks"]) * 5 if r["status"] == "finish" else None)
    for (e, t, d, l, c), S in sorted(G.items()):
        p = [100 * np.mean([x is not None for x in v]) for v in S.values()]; L = [x for v in S.values() for x in v if x is not None]; N = [nominal(e, s, t) for s in S]; lo, hi = boot(p); m, se = ms(p); vi = [n[2] for n in N if n[2] is not None]
        out.append(dict(event=e, tape=t, disturbance=d, level=l, controller=c, seeds=len(S), runs=sum(map(len, S.values())), survival_pct=m, survival_se=se, survival_lo=float(lo), survival_hi=float(hi), median_loss_ms=float(np.median(L)) if L else float("nan"), nominal_s=float(np.mean([n[1] for n in N])) * .005, gain_start_pct=float(np.mean([100 * (1 - n[1] / n[0]) for n in N])), gain_start_se=ms([100 * (1 - n[1] / n[0]) for n in N])[1], clearance_violation_sum_mm=1e3 * float(np.mean(vi)) if vi else float("nan")))
    write(f"{ROOT}/data/fig2_robustness.csv", out); return out
def main():
    R = summary(); g = lambda **k: [r for r in R if all(r[a] == b for a, b in k.items())]; fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.5), constrained_layout=True, width_ratios=[1.15, 1.15, .8])
    for i, e in enumerate(NAME):
        for j, (c, tt) in enumerate((("open", "open loop"), ("tvlqr", "with TV-LQR"))):
            a = ax[i, j]
            for t, col in zip(BK, SEQ):
                y = [g(event=e, tape=t, disturbance="noise", level=s, controller=c) for s in SIG]; a.plot(range(5), [q[0]["survival_pct"] if q else np.nan for q in y], color=col, marker="o", ms=3.5, label=LAB[t]); z = g(event=e, tape=t, disturbance="lag", controller=c); z and a.plot(5.6 + .12 * (BK.index(t) - 2), z[0]["survival_pct"], "o", color=col, ms=4)
            y = [g(event=e, tape="ppo", disturbance="noise", level=s, controller="network") for s in SIG]; a.plot(range(5), [q[0]["survival_pct"] if q else np.nan for q in y], color=INK2, ls=(0, (4, 2)), lw=1.2, label="network, closed loop"); z = g(event=e, tape="ppo", disturbance="lag", controller="network"); z and a.plot([5.2, 6], [z[0]["survival_pct"]] * 2, color=INK2, ls=(0, (4, 2)), lw=1.2)
            a.set_xticks([0, 1, 2, 3, 4, 5.6], ["$10^{-6}$", "$10^{-5}$", "$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "new\ndelays"]); a.set_ylim(-4, 104); a.set_title(f"({'abcdef'[3 * i + j]}) {NAME[e]}, {tt}"); a.set_ylabel("runs reaching the finish (%)"); a.set_xlabel("action noise σ (rad)") if i else None
        a = ax[i, 2]; q = [g(event=e, tape=t, disturbance="noise", level=SIG[0], controller="open") for t in BK]
        for x, (v, col) in enumerate(zip(q, SEQ)):
            if v: a.bar(x, v[0]["gain_start_pct"], .7, color=col); a.errorbar(x, v[0]["gain_start_pct"], v[0]["gain_start_se"], color=INK, lw=.8); a.text(x, v[0]["gain_start_pct"] + v[0]["gain_start_se"] + .08, f"{v[0]['gain_start_pct']:.1f}", ha="center", fontsize=7)
        a.set_xticks(range(5), [LAB[t].replace(" ", "\n") for t in BK]); a.grid(axis="x", visible=False); a.set_title(f"({'abcdef'[3 * i + 2]}) {NAME[e]}, speed"); a.set_ylabel("faster than the start tape (%)"); a.set_xlabel("required clearance") if i else None
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncols=6, title="DEFT-SQP with required clearance of open contacts", title_fontsize=7); save(fig, "fig2_robustness")
if __name__ == "__main__": main()
