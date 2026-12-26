"""Check every entry of paper/references.bib against Crossref or the arXiv API.

For each entry the title, the year and the family name of the first author
are compared with what the registry returns for the entry's DOI or arXiv
identifier.  The result is written to paper/bib_verification.json; the raw
answers are kept in paper/bib_evidence/.  Exit code 1 if any entry fails or
has neither a DOI nor an arXiv identifier.

    python scripts/verify_bib.py            # query the registries
    python scripts/verify_bib.py --offline  # use only paper/bib_evidence/
"""
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIB = ROOT / "paper" / "references.bib"
EVID = ROOT / "paper" / "bib_evidence"
OUT = ROOT / "paper" / "bib_verification.json"
UA = {"User-Agent": "bib-verifier/1.0"}
# Crossref carries no author list for this DOI; authors are taken from the paper itself.
NO_AUTHOR_IN_REGISTRY = {"10.5220/0001143902220229"}


def norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\\[a-zA-Z]+|[{}\\'\"`^~]", "", s)
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def parse_bib(text):
    out = []
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        fields = {}
        for f in re.finditer(r"(\w+)\s*=\s*\{(.*?)\}\s*,?\s*(?=\n\s*\w+\s*=|\Z)", m.group(3), re.S):
            fields[f.group(1).lower()] = " ".join(f.group(2).split())
        out.append((m.group(2).strip(), fields))
    return out


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def crossref(doi, offline):
    f = EVID / ("crossref_" + re.sub(r"[^A-Za-z0-9]+", "_", doi) + ".json")
    if not f.exists():
        if offline:
            return None
        f.write_bytes(get("https://api.crossref.org/works/" + urllib.parse.quote(doi)))
        time.sleep(1.0)
    m = json.loads(f.read_text(encoding="utf-8"))
    m = m.get("message", m)
    years = [m[k]["date-parts"][0][0] for k in ("published-print", "published-online", "published", "issued")
             if m.get(k) and m[k]["date-parts"][0][0]]
    return {"title": (m.get("title") or [""])[0],
            "years": sorted(set(years)),
            "first": (m.get("author") or [{}])[0].get("family", ""),
            "source": "crossref:" + doi}


def arxiv(ident, offline):
    f = EVID / ("arxiv_" + ident.replace("/", "_") + ".xml")
    if not f.exists():
        if offline:
            return None
        f.write_bytes(get("http://export.arxiv.org/api/query?id_list=" + ident))
        time.sleep(3.0)
    x = f.read_text(encoding="utf-8")
    e = x.split("<entry>")
    if len(e) < 2:
        return None
    e = e[1]
    names = re.findall(r"<name>(.*?)</name>", e)
    return {"title": " ".join(re.search(r"<title>(.*?)</title>", e, re.S).group(1).split()),
            "years": [int(re.search(r"<published>(\d{4})", e).group(1))],
            "first": names[0].split()[-1] if names else "",
            "source": "arxiv:" + ident}


def main():
    offline = "--offline" in sys.argv
    EVID.mkdir(exist_ok=True)
    rows, bad = [], 0
    for key, f in parse_bib(BIB.read_text(encoding="utf-8")):
        row = {"key": key, "doi": f.get("doi"), "arxiv": f.get("eprint")}
        reg = crossref(f["doi"], offline) if f.get("doi") else arxiv(f["eprint"], offline) if f.get("eprint") else None
        if reg is None:
            row.update(ok=False, reason="no identifier or no registry answer")
        else:
            first_bib = f.get("author", "").split(" and ")[0].split(",")[0]
            t_ok = norm(f.get("title", "")) == norm(reg["title"]) or norm(f.get("title", "")) in norm(reg["title"])
            y_ok = int(f.get("year", 0)) in reg["years"]
            a_ok = norm(first_bib) == norm(reg["first"]) or (f.get("doi") in NO_AUTHOR_IN_REGISTRY and not reg["first"])
            row.update(ok=bool(t_ok and y_ok and a_ok), title_ok=t_ok, year_ok=y_ok, first_author_ok=a_ok,
                       registry_title=reg["title"], registry_years=reg["years"],
                       registry_first_author=reg["first"], source=reg["source"])
        bad += not row["ok"]
        rows.append(row)
        print(("ok   " if row["ok"] else "FAIL ") + key + ("" if row["ok"] else "  " + json.dumps(row, ensure_ascii=True)))
    OUT.write_text(json.dumps({"entries": len(rows), "failed": bad, "rows": rows}, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    print(f"{len(rows)} entries, {bad} failed -> {OUT}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
