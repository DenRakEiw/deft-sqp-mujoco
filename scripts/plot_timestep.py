"""data/timestep_cliff.csv -> data/timestep_cliff_summary.csv and figures/fig4_timestep: is the contact cliff an artefact of the 5-ms physics step?"""
import csv, os
import numpy as np
from style import plt, C, INK, INK2, save
from stats import write
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"); H = (5., 2.5, 1., .5, .25)
KEY = (("duck", "Microduck, 4 tasks", "o"), ("Unitree", "Unitree G1", "s"), ("MuJoCo", "MuJoCo humanoid", "^"))
def boot(x, seeds, n=2000):
    """median with a 95 % interval that resamples whole seeds"""
    r = np.random.default_rng(0); g = {s: x[seeds == s] for s in np.unique(seeds)}; k = list(g); return (np.median(x), *np.percentile([np.median(np.concatenate([g[k[i]] for i in r.integers(0, len(k), len(k))])) for _ in range(n)], [2.5, 97.5]))
def main():
    R = [r for r in csv.DictReader(open(f"{D}/timestep_cliff.csv"))]; out = []; fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
    P = (("force_below_N", "contact force 1 nm below (N)", "(a) Force: jump stays"), ("base_velocity_jump_m_s", "jump of base velocity (m/s)", "(b) Velocity after one step"), ("shift_100ms_mm", "shift of the base (mm)", "(c) Position 100 ms later"))
    for j, (c, yl, ti) in enumerate(P):
        for i, (k, lab, mk) in enumerate(KEY):
            q = [r for r in R if r["system"].startswith(k)]
            if not q: continue
            Y = []
            for h in H:
                s = [r for r in q if float(r["timestep_ms"]) == h]; x = np.array([abs(float(r[c])) for r in s]); ok = np.isfinite(x); m = boot(x[ok], np.array([r["system"] + r["seed"] for r in s])[ok]); Y.append(m); out.append(dict(system=lab, timestep_ms=h, quantity=c, onsets=int(ok.sum()), runs=len({r["system"] + r["seed"] for r in s}), median=m[0], lo=m[1], hi=m[2]))
            Y = np.array(Y); ax[j].errorbar(H, Y[:, 0], [Y[:, 0] - Y[:, 1], Y[:, 2] - Y[:, 0]], color=C[i], marker=mk, ms=4, lw=1.5, elinewidth=.8, label=lab)
        ax[j].set_xscale("log"); ax[j].set_yscale("log"); ax[j].set_xticks(H, [f"{h:g}" for h in H]); ax[j].minorticks_off(); ax[j].set_xlabel("physics step (ms)"); ax[j].set_ylabel(yl); ax[j].set_title(ti)
    ax[0].set_ylim(5, 1000)
    for j in (1, 2): y = ax[j].get_ylim(); x = np.array([.25, 5]); ax[j].plot(x, x / 5 * y[1] * .7, color=INK2, lw=.8, ls=(0, (6, 4))); ax[j].text(.6, .6 / 5 * y[1] * .95, "∝ step", color=INK2, fontsize=7, ha="right")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncols=3); write(f"{D}/timestep_cliff_summary.csv", out); save(fig, "fig4_timestep")
if __name__ == "__main__": main()
