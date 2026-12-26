"""Small statistics helpers: everything is paired over the evaluation seeds, intervals are seed-level bootstraps."""
import csv, numpy as np
def boot(x, f=np.mean, n=10000):
    x = np.asarray(x, float); r = np.random.default_rng(0); return tuple(np.percentile(f(x[r.integers(0, len(x), (n, len(x)))], axis=1), [2.5, 97.5])) if len(x) > 1 else (float("nan"),) * 2
def ms(x): x = np.asarray(x, float); return (float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 1 else (float(x.mean()) if len(x) else float("nan"), float("nan"))
def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f: w = csv.DictWriter(f, keys); w.writeheader(); w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(path, len(rows), "rows")
