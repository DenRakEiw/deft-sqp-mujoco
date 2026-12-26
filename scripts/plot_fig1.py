"""Draws figures/fig1_anatomy from data/fig1_*.csv"""
import csv, os
import numpy as np
from style import plt, C, INK, INK2, save
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"); R = lambda n: list(csv.DictReader(open(f"{D}/{n}.csv")))
NAME = {"sprint-2m": "Sprint", "roller-sprint-2m": "Roller", "hill-climb-1m5": "Hill", "sock-heist-6m": "Heist"}
def main():
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.0), constrained_layout=True); a, b, c, d = ax.ravel()
    q = R("fig1_a_cliff_cut"); ev = R("fig1_a_cliff_events"); J = np.array([abs(float(x["jump_mm"])) for x in ev]); key = {}
    for x in q: key.setdefault((x["event"], x["seed"]), []).append((float(x["clearance_m"]) * 1e6, float(x["progress_mm"])))
    jump = {k: next(abs(float(x["jump_mm"])) for x in ev if (x["event"], x["seed"]) == k and (x["step"], x["substep"], x["geom"]) == next((y["step"], y["substep"], y["geom"]) for y in q if (y["event"], y["seed"]) == k)) for k in key}
    k = min((k for k in key if k[0] == "roller-sprint-2m"), key=lambda k: abs(jump[k] - 30)); v = np.array(sorted(key[k])); base = v[v[:, 0] > 0][0, 1]
    for m in (v[:, 0] < 0, v[:, 0] > 0): a.plot(v[m, 0], v[m, 1] - base, color=C[0])
    a.axvline(0, color=INK2, lw=.8, ls=(0, (6, 4))); a.set_xlabel("tyre clearance in one substep (µm)"); a.set_ylabel("shift of the finish position (mm)"); a.set_title("(a) Damping switches on at contact")
    a.text(.03, .62, f"{len(J)} contact onsets, 4 tasks:\nmedian jump {np.median(J):.0f} mm for 2 nm", transform=a.transAxes, ha="left", va="top", color=INK2, fontsize=7)
    q = [x for x in R("fig1_b_contacts") if x["kind"] == "mesh"]; an = np.array([float(x["angle_margin_rad"]) for x in q]) * 1e3; dp = -np.array([float(x["depth_m"]) for x in q]) * 1e3; mu = np.array([int(x["actual"]) > 1 for x in q]); pr = np.array([int(x["predicted"]) > 1 for x in q])
    rng = np.random.default_rng(0); xx = 1.6 - an
    for m, col, lab, mk in ((~mu, C[0], "one contact", "o"), (mu, C[1], "two or more", "s")): i = np.flatnonzero(m & (dp > 1e-4)); i = rng.choice(i, min(1500, len(i)), replace=False); b.scatter(xx[i].clip(1e-3), dp[i], s=7 if mk == "o" else 9, marker=mk, color=col, lw=0, alpha=.55, label=lab, rasterized=True)
    b.axvline(1.6, color=INK2, lw=.8, ls=(0, (6, 4))); b.set_xscale("log"); b.set_yscale("log"); b.set_xlabel("angle of the closest feature pair (mrad)"); b.set_ylabel("penetration (mm)"); b.set_ylim(5e-4, 300); b.text(1.9, 6e-4, "1.6 mrad", color=INK2, fontsize=7, va="bottom"); b.set_title("(b) Second contact: angle, not depth"); b.legend(loc="lower left", handletextpad=.2)
    b.text(.03, .97, f"rule vs. engine: {(pr & mu).sum()} / {mu.sum()} multiple,\n{(~pr & ~mu).sum()} / {(~mu).sum()} single correct", transform=b.transAxes, va="top", color=INK2, fontsize=7, bbox=dict(fc="white", ec="none", alpha=.8, pad=1))
    q = R("fig1_c_clipping"); w = .34
    for j, (t, lab) in enumerate((("raw", "raw policy output"), ("desaturated", "desaturated"))):
        y = np.array([[100 * float(x["share_dead_measured"]) for x in q if x["event"] == e and x["tape"] == t] for e in NAME]); x = np.arange(4) + (j - .5) * (w + .04); mean = y.mean(1); c.bar(x, mean, w, color=C[j], label=lab); c.errorbar(x, mean, y.std(1, ddof=1) / np.sqrt(y.shape[1]), fmt="none", ecolor=INK, lw=.8)
        for u, z in zip(x, mean): c.text(u, z + 1.6, f"{z:.0f}", ha="center", fontsize=7)
    c.set_xticks(range(4), NAME.values()); c.grid(axis="x", visible=False); c.set_ylabel("action values without any effect (%)"); c.set_title("(c) Servo saturation hides the gradient"); c.legend(loc="upper right"); c.set_ylim(0, 52); c.text(.98, .76, "state difference 0.0 on all\n120 runs", transform=c.transAxes, ha="right", va="top", color=INK2, fontsize=7)
    q = R("fig1_d_facets")
    for n, col, lab in (("mesh", C[0], "tyre mesh (663 hull vertices)"), ("cylinder", C[1], "analytic cylinder")): x = np.array([(float(z["angle_deg"]), float(z["spin_change_rad_s"])) for z in q if z["wheel"] == n]); d.plot(*x.T, color=col, lw=1.2, label=lab, drawstyle="steps-mid" if n == "mesh" else None)
    d.set_xlabel("wheel angle (deg)"); d.set_ylabel("spin change in one 5 ms step (rad/s)"); d.set_title("(d) Wheel facets act as a cogwheel"); d.legend(loc="center right", bbox_to_anchor=(1, .33)); d.set_ylim(0)
    save(fig, "fig1_anatomy")
if __name__ == "__main__": main()
