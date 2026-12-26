"""Replays every stored tape of an experiment in the exact kernel and compares the finish time bit by bit.   verify_tapes.py <exp> <workers>"""
import sys
from common_run import *
def check(exp, k):
    import env_wrap as W; q = json.load(open(f"{ROOT}/data/raw/{exp}/{k}.json"))
    if q["status"] != "finish": return k, "no tape"
    r = W.Problem(q["event"], q["seed"], **(q["patch"] or {})).roll(np.load(f"{ROOT}/data/raw/{exp}/{k}.npz")["a"]); return k, "ok" if r.ok and r.v == q["v"] else f"DIFF {r.v} {q['v']}"
if __name__ == "__main__":
    ks = [f[:-5] for f in sorted(os.listdir(f"{ROOT}/data/raw/{sys.argv[1]}")) if f.endswith(".json")]; R = list(pool([(check, (sys.argv[1], k), {}) for k in ks], int(sys.argv[2]))); print(len(R), "tapes,", sum(m == "ok" for _, m in R), "exact", [x for x in R if x[1] not in ("ok", "no tape")][:5])
