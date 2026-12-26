"""Shared figure style (static light figures)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]; INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": INK2, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
    "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.6, "pdf.fonttype": 42, "savefig.dpi": 220})
def save(fig, name):
    import os; r = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", name); fig.savefig(r + ".pdf", metadata={"CreationDate": None}); fig.savefig(r + ".png"); plt.close(fig)
