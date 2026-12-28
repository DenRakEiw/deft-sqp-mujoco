"""Draws figures/fig3_unitree_g1 from data/g1_*.csv and data/table3_unitree_g1_runs.csv"""
import csv, os
import numpy as np
from style import plt, C, INK, INK2, save
from stats import ms
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"); R = lambda n: list(csv.DictReader(open(f"{D}/{n}.csv")))
LAB = {"raw_cma": "CMA-\nES", "raw_sa": "search\nraw", "desat_sa": "search\ndesat.", "spline_ps": "spline\nsampl.", "spline_cma": "spline\nCMA-\nES", "fd_ilqr": "FD-\niLQR", "fd_ilqr_speed": "FD-\niLQR\nspeed\nrows", "ms_sqp": "DEFT-\nSQP"}
GR = {"hip pitch": "hip_pitch", "hip roll/yaw": "hip_(roll|yaw)", "knee": "knee", "ankle": "ankle", "waist": "waist", "shoulder/elbow": "shoulder|elbow", "wrist": "wrist"}
def main():
    import re
    fig, ax = plt.subplots(2, 3, figsize=(9.6, 5.0), constrained_layout=True); a, tl, b, c, an, d = ax.ravel(); ev, cut = R("g1_anatomy_cliff"), R("g1_anatomy_cut"); J = np.array([abs(float(x["jump_mm"])) for x in ev]); S = {}
    for x in cut: S.setdefault(x["seed"], []).append((float(x["clearance_m"]) * 1e6, float(x["progress_mm"])))
    S = {k: np.array(sorted(v)) for k, v in S.items()}; S = {k: v for k, v in S.items() if np.isfinite(v).all()}; jp = {k: abs(np.diff(v[np.abs(v[:, 0]) < 2e-3, 1])[0]) for k, v in S.items()}; k = min(jp, key=lambda k: abs(jp[k] - np.median(J))); v = S[k]; base = v[v[:, 0] > 0][0, 1]
    for m in (v[:, 0] < 0, v[:, 0] > 0): a.plot(v[m, 0], v[m, 1] - base, color=C[0])
    a.axvline(0, color=INK2, lw=.8, ls=(0, (6, 4))); a.set_xlabel("clearance of one foot-capsule end (µm)"); a.set_ylabel("shift of the pelvis at the finish (mm)"); a.set_title("(a) G1: jump at foot contact"); a.margins(y=.25); a.text(.03, .97, f"{len(J)} contact onsets, {len(set(x['seed'] for x in ev))} seeds:\nmedian jump {np.median(J):.2g} mm for 2 nm", transform=a.transAxes, va="top", color=INK2, fontsize=7)
    q = [x for x in R("g1_torque_limit_jump") if x["integrator"] == "implicitfast"]
    for h, col in zip(("0.005", "0.002", "0.0005"), C):
        v = np.array(sorted((float(x["torque_minus_limit_Nm"]), float(x["knee_velocity_rad_s"])) for x in q if float(x["timestep_s"]) == float(h)))
        for m in (v[:, 0] < 0, v[:, 0] > 0): tl.plot(*v[m].T, color=col, label=f"{1e3 * float(h):g} ms step" if m[0] else None)
    tl.axvline(0, color=INK2, lw=.8, ls=(0, (6, 4))); tl.set_xlabel("demanded torque minus limit, knee (Nm)"); tl.set_ylabel("knee velocity after one step (rad/s)"); tl.set_title("(b) Second cliff: the torque limit"); tl.legend(loc="upper left"); tl.set_ylim(0, 18)
    A = R("table3_unitree_g1_anytime")
    for k, col in zip(("raw_cma", "raw_sa", "desat_sa", "fd_ilqr", "ms_sqp", "fd_ilqr_speed", "spline_ps", "spline_cma"), (*C[:5], C[6], C[7], C[5])): v = np.array([(float(x["cpu_s"]), float(x["gain_start_pct"])) for x in A if x["method"] == k]); an.plot(*v.T, color=col, marker="o", ms=3, ls="--" if k == "fd_ilqr_speed" else "-", label=LAB[k].replace("-\n", "-").replace("\n", " "))
    an.set_xscale("log"); an.set_xticks([1, 2, 5, 10, 20, 60], ["1", "2", "5", "10", "20", "60"]); an.minorticks_off(); an.set_xlabel("CPU time (s)"); an.set_ylabel("faster than the controller (%)"); an.set_title("(e) Progress over time"); an.legend(loc="upper left", ncol=2, fontsize=6.5, columnspacing=1.2); an.set_ylim(0, 34)
    q = R("g1_saturation"); w = .36
    for i, (key, t, lab) in enumerate((("saturated_substeps", "raw", "substeps at the torque limit"), ("dead_columns", "raw", "action values without effect"), ("dead_columns", "desaturated", "without effect, desaturated"))):
        y = [100 * np.mean([float(x[key]) for x in q if x["tape"] == t and re.search(p, x["joint"])]) for p in GR.values()]; b.barh(np.arange(len(GR)) + (i - 1) * .27, y, .24, color=C[i], label=lab)
        [b.annotate(f"{z:.1f}", (z, u + (i - 1) * .27), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6) for u, z in enumerate(y) if z >= .05]
    b.margins(x=.12); b.set_yticks(range(len(GR)), GR); b.invert_yaxis(); b.grid(axis="y", visible=False); b.set_xlabel("share (%)"); b.set_title("(c) Limits of the start controller"); b.legend(loc="lower right", fontsize=6.5)
    q = R("table3_unitree_g1_runs"); K = list(LAB); g = {k: {x["seed"]: 100 * (1 - float(x["time_s"]) / float(x["start_s"])) for x in q if x["method"] == k} for k in K}; rng = np.random.default_rng(0)
    for i, k in enumerate(K):
        y = np.array(list(g[k].values())); c.plot(i + rng.uniform(-.16, .16, len(y)), y, "o", ms=3, color=C[0], alpha=.45, mew=0); m, s = ms(y); c.errorbar(i, m, s, fmt="_", ms=16, mew=2, color=INK, lw=1); c.annotate(f"{m:.1f}", (i, y.max()), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7)
    c.set_xticks(range(len(K)), LAB.values(), fontsize=5.4); c.grid(axis="x", visible=False); c.set_ylabel("faster than the controller (%)"); c.set_title("(d) Same solvers, same CPU budget"); c.set_ylim(0, c.get_ylim()[1] * 1.06); c.set_xlim(-.5, len(K) - .5)
    K = {"controller": "start", **LAB}
    for i, k in enumerate(K): y = np.array([float(x["pelvis_minus_com_mm"]) for x in q if x["method"] == k]); d.plot(i + rng.uniform(-.16, .16, len(y)), y, "o", ms=3, color=C[1], alpha=.45, mew=0); m, s = ms(y); d.errorbar(i, m, s, fmt="_", ms=16, mew=2, color=INK, lw=1); d.annotate(f"{m:.0f}", (i, y.max()), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7)
    d.axhline(0, color=INK2, lw=.8); d.set_xticks(range(len(K)), K.values(), fontsize=5.2); d.grid(axis="x", visible=False); d.set_ylabel("pelvis ahead of the centre of mass (mm)"); d.set_title("(f) What the finish line rewards"); d.set_xlim(-.5, len(K) - .5); d.set_ylim(d.get_ylim()[0], d.get_ylim()[1] * 1.06); save(fig, "fig3_unitree_g1")
if __name__ == "__main__": main()
