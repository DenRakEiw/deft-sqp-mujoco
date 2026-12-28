"""Draws figures/fig3_cross_domain: Unitree G1 (top) and Shadow Hand (bottom), the same three questions: jump at contact, commands without effect, solvers at the same CPU budget. plot_cross_domain.py hands -> figures/fig5_dexterous_hands: Shadow Hand (top) and Faive Hand P0 (bottom)"""
import re
import sys
import numpy as np
from style import plt, C, INK, INK2, save
from stats import ms
from plot_fig3 import R, LAB
def step(ax, v, xl, yl, title, note):
    for m in (v[:, 0] < 0, v[:, 0] > 0): ax.plot(v[m, 0], v[m, 1], color=C[0])
    ax.axvline(0, color=INK2, lw=.8, ls=(0, (6, 4))); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title); lo, hi = np.nanmin(v[:, 1]), np.nanmax(v[:, 1]); ax.set_ylim(lo - .15 * (hi - lo), hi + .5 * (hi - lo)); ax.text(.03, .97, note, transform=ax.transAxes, va="top", color=INK2, fontsize=7)
def pick(S, J):
    """the seed whose jump is closest to the median of all onsets"""
    S = {k: np.array(sorted(v)) for k, v in S.items()}; jp = {k: abs(np.diff(v[np.abs(v[:, 0]) < 2e-3, 1])[0]) for k, v in S.items() if np.isfinite(v).all()}; k = min(jp, key=lambda k: abs(jp[k] - np.median(J))); v = S[k].copy(); v[:, 1] -= v[v[:, 0] > 0][0, 1]; return k, v
def bars(ax, groups, series, title, loc="lower right"):
    for i, (lab, y) in enumerate(series): ax.barh(np.arange(len(groups)) + (i - 1) * .27, y, .24, color=C[i], label=lab); [ax.annotate(f"{z:.1f}", (z, u + (i - 1) * .27), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6) for u, z in enumerate(y) if z >= .05]
    ax.margins(x=.14); ax.set_yticks(range(len(groups)), groups); ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.set_xlabel("share (%)"); ax.set_title(title); ax.legend(loc=loc, fontsize=6)
def dots(ax, g, yl, title, fmt, LAB=LAB):
    rng = np.random.default_rng(0)
    for i, k in enumerate(LAB): y = np.array(g[k]); ax.plot(i + rng.uniform(-.16, .16, len(y)), y, "o", ms=3, color=C[0], alpha=.45, mew=0); m, s = ms(y); ax.errorbar(i, m, s, fmt="_", ms=16, mew=2, color=INK, lw=1); ax.annotate(format(m, fmt), (i, y.max()), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(LAB)), LAB.values(), fontsize=5.4); ax.grid(axis="x", visible=False); ax.set_ylabel(yl); ax.set_title(title); ax.set_ylim(min(0, ax.get_ylim()[0]), ax.get_ylim()[1] * 1.06); ax.set_xlim(-.5, len(LAB) - .5)
LAB2 = {"raw_cma": "CMA-\nES", "raw_sa": "search\nraw", "desat_sa": "search\ndesat.", "spline_ps": "spline\nsampl.", "spline_cma": "spline\nCMA-\nES", "fd_ilqr": "FD-\niLQR", "fd_ms": "FD,\nsame\nsolver", "desat_ilqr": "iLQR\ndesat.", "ms_sqp": "DEFT-\nSQP"}
SHADOW = dict(tag="shadow", tab="table4_shadow_hand", name="Shadow Hand", GR={"wrist": "WR", "thumb": "TH", "spread (J4, J5)": "FJ4|LFJ5", "flexion (J3)": "FJ3", "tendon (J0)": "J0"})
FAIVE = dict(tag="faive", tab="table4b_faive_hand", name="Faive Hand", GR={"thumb base": "thumb_base", "thumb curl": "thumb_pp2mp", "finger base": "root2(index|middle|ring|pinky)", "finger curl": "(index|middle|ring|pinky)_pp2mp"})
def strips(ax, y, z, title):
    """end shift for 2 nm with and without crossing a contact boundary, one dot per onset, log scale"""
    rng = np.random.default_rng(0)
    for i, v in enumerate((y, z)): v = np.maximum(v, 1e-7); ax.plot(i + rng.uniform(-.2, .2, len(v)), v, "o", ms=2.5, color=C[i], alpha=.4, mew=0); m = np.median(v); ax.plot([i - .28, i + .28], [m, m], color=INK, lw=2); ax.text(i + .31, m, f"{m:.2g} mm", va="center", fontsize=7)
    ax.set_yscale("log"); ax.set_xticks([0, 1], ["across the contact\nboundary", "same 2 nm,\nno boundary"], fontsize=6.5); ax.set_xlim(-.5, 1.75); ax.grid(axis="x", visible=False); ax.set_ylabel("end shift of the ball (mm)"); ax.set_title(title)
def hand(ax, h, let):
    """effect of 2 nm, limits and solvers of one hand on the last three axes; with four axes the first one shows a cut"""
    ev = [x for x in R(h["tag"] + "_onsets") if x["both_valid"] == "1"]; J = np.array([abs(float(x["jump_position_mm"])) for x in ev]); W = np.array([abs(float(x["jump_turn_rate_deg_s"])) for x in ev]); Z = np.array([abs(float(x["control_2nm_position_mm"])) for x in ev]); S = {}; ax = list(ax); let = list(let)
    for x in R(h["tag"] + "_anatomy_cliff"): S.setdefault(x["seed"], []).append((float(x["distance_um"]), float(x["end_turn_rate_deg_s"])))
    if len(ax) == 4: step(ax.pop(0), pick(S, W)[1], "distance finger to ball (µm)", "change of final turn rate (deg/s)", f"({let.pop(0)}) {h['name']}: one cut", f"median jump at 0 over {len(J)} onsets,\n{len(set(x['seed'] for x in ev))} seeds: {np.median(W):.0f} deg/s")
    strips(ax[0], J, Z, f"({let[0]}) {h['name']}: effect of 2 nm")
    q = R(h["tag"] + "_saturation"); f = lambda c, t: [100 * np.mean([float(x[c]) for x in q if x["tape"] == t and re.search(p, x["actuator"])]) for p in h["GR"].values()]
    bars(ax[1], list(h["GR"]), (("steps at ctrlrange or forcerange", f("limited", "raw")), ("commands without effect", f("dead_columns", "raw")), ("without effect, desaturated", f("dead_columns", "desaturated"))), f"({let[1]}) {h['name']}: actuator limits", "upper right")
    r = R(h["tab"] + "_runs"); L = {k: v for k, v in LAB2.items() if any(x["method"] == k for x in r)}; dots(ax[2], {k: [float(x["rotation_deg"]) - float(x["start_deg"]) for x in r if x["method"] == k] for k in L}, "rotation gained (deg)", f"({let[2]}) {h['name']}: 45 s CPU", ".0f", L)
def hands():
    fig, ax = plt.subplots(2, 4, figsize=(12.4, 5.0), constrained_layout=True); hand(ax[0], SHADOW, "abcd"); hand(ax[1], FAIVE, "efgh"); save(fig, "fig5_dexterous_hands")
def main():
    fig, ax = plt.subplots(2, 3, figsize=(9.6, 5.0), constrained_layout=True); ev = R("g1_anatomy_cliff"); J = np.array([abs(float(x["jump_mm"])) for x in ev]); S = {}
    for x in R("g1_anatomy_cut"): S.setdefault(x["seed"], []).append((1e6 * float(x["clearance_m"]), float(x["progress_mm"])))
    step(ax[0, 0], pick(S, J)[1], "clearance of one foot-capsule end (µm)", "shift of the pelvis at the finish (mm)", "(a) Unitree G1: foot contact", f"{len(J)} contact onsets, 20 seeds:\nmedian jump {np.median(J):.2g} mm for 2 nm")
    q = R("g1_saturation"); GR = {"hip": "hip", "knee": "knee", "ankle": "ankle", "waist": "waist", "arm": "shoulder|elbow|wrist"}; f = lambda c, t: [100 * np.mean([float(x[c]) for x in q if x["tape"] == t and re.search(p, x["joint"])]) for p in GR.values()]
    bars(ax[0, 1], list(GR), (("substeps at the torque limit", f("saturated_substeps", "raw")), ("commands without effect", f("dead_columns", "raw")), ("without effect, desaturated", f("dead_columns", "desaturated"))), "(b) G1: limits of the start controller")
    r = R("table3_unitree_g1_runs"); dots(ax[0, 2], {k: [100 * (1 - float(x["time_s"]) / float(x["start_s"])) for x in r if x["method"] == k] for k in LAB}, "faster than the controller (%)", "(c) G1 sprint start, 60 s CPU", ".1f")
    hand(ax[1], SHADOW, "def"); save(fig, "fig3_cross_domain")
if __name__ == "__main__": (hands if "hands" in sys.argv else main)()
