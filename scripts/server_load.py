"""Was the rented server busy? The budget is CPU time, but a neighbour on the same machine still slows a run down: it then waits (wall time above CPU time) and gets fewer physics steps per CPU second.
A run counts as disturbed if wall_s / cpu_s > 1.05 (rule independent of the result). The methods of a block run in random order, so the disturbance is noise, not a bias.
server_load.py    writes data/server_load.csv (disturbed runs per table and method) and data/server_load_sensitivity.csv (primary family and hybrid comparison without disturbed runs; post hoc, no Holm correction)"""
import glob, json, os
from stats import D, DUCK, TASKS, compare, values, write
LIMIT = 1.05; RAW = {"table1": "table1", "table1_long": "table1_long", "table3_unitree_g1": "table3_ppo", "table4_shadow_hand": "table4", "table4b_faive_hand": "table4b"}
def load(tab):
    """(task or None, seed, method) -> wall time / CPU time"""
    out = {}
    for f in sorted(glob.glob(f"{D}/raw/{RAW[tab]}/*.json")):
        d = json.load(open(f)); m = d.get("solver") or d.get("method")
        if d.get("cpu_s"): out[d.get("event"), d["seed"], m] = d["wall_s"] / d["cpu_s"]
    return out
def main():
    L = {t: load(t) for t in RAW}; A = []; B = []
    for t, q in L.items():
        for m in sorted({k[2] for k in q}): v = [x for k, x in q.items() if k[2] == m]; A.append(dict(table=t, method=m, runs=len(v), disturbed=sum(x > LIMIT for x in v), wall_over_cpu_max=max(v)))
    C = [("primary", tab, e, "ms_sqp", c) for e, tab, c in TASKS] + [("hybrid", tab, e, "deft_then_sa", "fd_ms_then_sa") for tab in ("table1", "table1_long") for e in DUCK]
    for fam, tab, e, a, b in C:
        V = values(e, tab); q = L[tab]; k = e if e in DUCK else None
        calm = lambda s: all(q[k, s, m] <= LIMIT for m in (a, b)); every = compare(V[a], V[b], e in ("shadow", "faive")); some = compare({s: x for s, x in V[a].items() if calm(s)}, V[b], e in ("shadow", "faive"))
        B.append(dict(family=fam, table=tab, task=e, method=a, control=b, unit=every["unit"], **{"all_" + k: every[k] for k in ("seeds", "advantage_mean", "advantage_lo", "advantage_hi", "p_raw")}, **{"calm_" + k: some[k] for k in ("seeds", "advantage_mean", "advantage_lo", "advantage_hi", "p_raw")}))
    write(f"{D}/server_load.csv", A); write(f"{D}/server_load_sensitivity.csv", B)
if __name__ == "__main__": main()
