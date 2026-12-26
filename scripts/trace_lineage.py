"""Follow every candidate checkpoint back to an uninitialised network, from the run folders themselves (read only)."""
import glob, hashlib, json, os, re, sys
ROOTS = ["/mnt/f/hf_duck/microduck-challenges/logs/rsl_rl", "/mnt/f/hf_duck/mdc-070/logs/rsl_rl"]
SPRINTER = {"hr1-g2a2": "g2a2", "hr2-ns1": "ns1"}  # logs/heist_night1.sh: MICRODUCK_SPRINTER=logs/bases/<base>.pt

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def find(name):
    for r in ROOTS:
        for p in glob.glob(f"{r}/*/{name}") + glob.glob(f"{r}/*/*_{name}") + glob.glob(f"{r}/*/old/*{name}"):
            if os.path.isdir(p): return p

def chain(run, ck):
    out = []
    while run:
        d = find(run)
        if d is None: out.append(dict(run=run, error="run folder not found")); break
        if not os.path.exists(f"{d}/params/agent.yaml"): out.append(dict(run=run, error="no agent.yaml in the run folder")); break
        y = open(f"{d}/params/agent.yaml").read(); g = lambda k: (re.search(rf"^\s*{k}:\s*(.*)$", y, re.M) or [None, ""])[1].strip()
        pv = json.load(open(f"{d}/provenance.json")) if os.path.exists(f"{d}/provenance.json") else {}
        f = f"{d}/model_{ck}.pt"; short = os.path.basename(d).split("_", 2)[-1]
        out.append(dict(run=os.path.basename(d), checkpoint=ck, pt_sha256=sha(f) if os.path.exists(f) else None, task=pv.get("task"), seed=pv.get("seed"),
                        commit=pv.get("commit"), dirty=pv.get("dirty"), repo=pv.get("repo"), base=pv.get("base"), started=pv.get("started"), resume=g("resume")))
        if g("resume") == "true": run, ck = g("load_run"), re.search(r"model_(\d+)", g("load_checkpoint"))[1]
        elif short in SPRINTER:
            b = sorted(glob.glob(f"/mnt/f/hf_duck/mdc-070/logs/bases/{SPRINTER[short]}_*.pt"))[0]; ck = re.search(r"_(\d+)\.pt", b)[1]
            out[-1]["warm_start"] = dict(file=b, sha256=sha(b)); run = SPRINTER[short]
        else: break
    return out

if __name__ == "__main__":
    for a in sys.argv[1:]:
        run, ck = a.rsplit(":", 1)
        print("##", a)
        for c in chain(run, ck): print("  ", {k: (v[:16] if k == "pt_sha256" and v else v) for k, v in c.items()})
