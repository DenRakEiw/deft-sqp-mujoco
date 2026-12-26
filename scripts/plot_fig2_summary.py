"""data/fig2_robustness.csv -> figures/fig2_robustness_summary (two fields, three curves, bars for new delays).

A reduced view of the same data as figures/fig2_robustness (scripts/plot_fig2.py), which is left untouched.
Shown: the DEFT-SQP tape with 1 nm clearance replayed open loop and with the TV-LQR, and the policy
network in closed loop. Bands and whiskers are the 95 % bootstrap intervals from the CSV. Reads only the CSV.
"""
import csv, os
from style import plt, C, INK, INK2, save

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NAME = {"sprint-2m": "Sprint", "roller-sprint-2m": "Roller"}
SIG = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
SERIES = (("bk1e-09", "open", "tape, open loop", C[1], "o"),
          ("bk1e-09", "tvlqr", "tape with TV-LQR", C[0], "s"),
          ("ppo", "network", "network, closed loop", INK2, "^"))


def main():
    R = list(csv.DictReader(open(f"{ROOT}/data/fig2_robustness.csv")))

    def get(e, t, d, l, c):
        r = [x for x in R if x["event"] == e and x["tape"] == t and x["disturbance"] == d and x["controller"] == c and abs(float(x["level"]) - l) <= 1e-12 * max(1, l)]
        assert len(r) == 1, (e, t, d, l, c, len(r))
        return tuple(float(r[0][k]) for k in ("survival_pct", "survival_lo", "survival_hi"))

    fig, ax = plt.subplots(1, 5, figsize=(7.2, 2.75), constrained_layout=True, width_ratios=[3, 1.7, .1, 3, 1.7])
    ax[2].axis("off")
    for i, e in enumerate(NAME):
        a, b = ax[3 * i], ax[3 * i + 1]
        for t, c, lab, col, mk in SERIES:
            y = [get(e, t, "noise", s, c) for s in SIG]; x = range(len(SIG))
            a.fill_between(x, [v[1] for v in y], [v[2] for v in y], color=col, alpha=.15, lw=0)
            a.plot(x, [v[0] for v in y], color=col, marker=mk, ms=4, label=lab)
        a.set_xticks(range(5), ["$10^{-6}$", "$10^{-5}$", "$10^{-4}$", "$10^{-3}$", "$10^{-2}$"]); a.set_ylim(-4, 108); a.set_yticks(range(0, 101, 20))
        a.set_xlabel("action noise σ (rad)"); a.set_title(f"({'ac'[i]}) {NAME[e]}: action noise")
        if i == 0: a.set_ylabel("runs reaching the finish (%)")
        for k, (t, c, lab, col, mk) in enumerate(SERIES):
            v, lo, hi = get(e, t, "lag", 0.0, c)
            b.bar(k, v, .68, color=col); b.errorbar(k, v, [[v - lo], [hi - v]], color=INK, lw=.8)
            b.text(k, hi + 2.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
        b.set_xticks(range(3), ["open\nloop", "TV-\nLQR", "net-\nwork"]); b.set_ylim(-4, 108); b.set_yticks(range(0, 101, 20)); b.set_yticklabels([]); b.grid(axis="x", visible=False)
        b.set_title(f"({'bd'[i]}) new delays")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncols=3)
    save(fig, "fig2_robustness_summary")


if __name__ == "__main__":
    main()
