"""Record a finished run in bug-hunt/KNOWN.md (step 4.6 of the README).

Usage: python3 bug-hunt/tools/triage_known.py <run> <spec.json> [--head <commit>]

Adds one `## Kn` entry per finding in runs/<run>/REPORT.md's finding table, numbered from the
highest K-id in KNOWN.md + 1, and, for a run with fix-check units, prefixes the Status line of
every checked item with its verdict from runs/<run>/fixcheck.json (the old status is kept after
"; was: "). Updates the "next new entry is Kn" sentence of the header. spec.json:

  {"relnote": {"F001": "one or two sentences for the Notes line", ...},   # one per finding
   "rel":     {"F001": ["K211"], ...},       # optional: KNOWN items a finding is a gap of
   "fixpr":   {"K211": "c42b5a3", ...},      # fix-check runs: commit of each item's fix
   "prs":     {"c42b5a3": "#134", ...},      # optional: PR number per commit, for the status
   "extra":   {"K161": "text", ...}}         # optional: appended to an item's new status

Read the result before committing: titles come from the report table verbatim.
"""

import json
import re
import sys
from pathlib import Path


def main() -> None:
    args = sys.argv[1:]
    head = "HEAD"
    if "--head" in args:
        i = args.index("--head")
        head = args[i + 1]
        del args[i : i + 2]
    run, spec_path = args
    spec = json.loads(Path(spec_path).read_text())
    rd = Path("bug-hunt/runs") / run
    known = Path("bug-hunt/KNOWN.md")
    t = known.read_text()
    # IDs are never reused: a consolidation may have dropped the highest entries, so also take the
    # header's "next new entry is Kn" into account.
    nextk = max(int(x) for x in re.findall(r"^## K(\d+):", t, re.MULTILINE)) + 1
    hdr = re.search(r"so the next new entry is K(\d+)\.", t)
    if hdr:
        nextk = max(nextk, int(hdr.group(1)))
    rows = {}
    row_re = r"^\| (F\d{3}) \| (\w+) \| (\w+) \| ([^|]+) \| (.+?) \| ([^|]+) \| \["
    for m in re.finditer(row_re, (rd / "REPORT.md").read_text(), re.MULTILINE):
        rows[m.group(1)] = {"sev": m.group(2), "title": m.group(5).strip().replace("`", ""), "loc": m.group(6).strip()}
    fs = sorted(rows)
    if fs != sorted(spec["relnote"]):
        sys.exit(f"findings in the report {fs} != relnote keys {sorted(spec['relnote'])}")
    repros = sorted(p.name for p in (rd / "repros").iterdir()) if (rd / "repros").is_dir() else []
    newk, entries = {}, []
    for i, f in enumerate(fs, start=nextk):
        k = f"K{i}"
        newk[f] = k
        r = rows[f]
        files = [x for x in repros if re.match(rf"{f}(_\w+)?\.(py|rs)$", x) or x.endswith(f"__{f.lower()}.rs")]
        rel = spec.get("rel", {}).get(f, [])
        notes = f"{rd}/findings/{f}.md; repros in {rd}/repros/: {', '.join(files) or 'none'}. {spec['relnote'][f]}"
        if rel:
            notes += f" Related: {', '.join(rel)}."
        entries.append(
            f"## {k}: {r['title']}\n- Status: open (found in run {run} as {f}, {r['sev']})\n"
            f"- Location: {r['loc']}\n- Notes: {notes}\n"
        )
    byk: dict[str, list[str]] = {}
    for f, ks in spec.get("rel", {}).items():
        for k in ks:
            byk.setdefault(k, []).append(newk[f])
    fc_path = rd / "fixcheck.json"
    items = json.loads(fc_path.read_text())["fixcheck"] if fc_path.exists() else []
    prs = spec.get("prs", {})

    def status(k: str, v: str) -> str:
        c = spec["fixpr"].get(k, "?")
        pr = f"{c} ({prs[c]})" if c in prs else c
        see = ", ".join(byk.get(k, []))
        at = f"at main {head}"
        s = {
            "fixed": f"fixed in {pr}, verified {at}" + (f"; related: {see}" if see else ""),
            "fixed-incomplete": f"fixed in {pr}, incomplete {at}: see {see}",
            "fixed-with-regression": f"fixed in {pr}, with a regression {at}: see {see}",
            "not-fixed": f"open {at}: the claimed fix is not there",
            "documented": f"documented in {pr}, verified {at}" + (f"; see {see}" if see else ""),
            "documented-inaccurate": f"documented in {pr}, incomplete {at}: see {see}",
            "todo-present": f"open, a TODO in the code since {pr}, verified {at}",
            "todo-missing": f"open {at}: the claimed TODO is not there",
            "unclear": f"unclear {at}",
        }[v]
        extra = spec.get("extra", {}).get(k)
        return s + (f"; {extra}" if extra else "") + f" (run {run})"

    for it in items:
        k, v = it["k"], it["verdict"]
        m = re.search(r"^(## " + k + r":[^\n]*\n- Status: )([^\n]*)$", t, re.MULTILINE)
        if not m:
            sys.exit(f"{k} not in KNOWN.md")
        t = t[: m.start(2)] + status(k, v) + "; was: " + m.group(2) + t[m.end(2) :]
    last = nextk + len(fs) - 1
    t = t.rstrip("\n") + "\n\n" + "\n".join(entries)
    t = re.sub(r"so the next new entry is K\d+\.", f"so the next new entry is K{last + 1}.", t, count=1)
    known.write_text(t)
    print(f"{len(items)} statuses updated; " + ", ".join(f"{f} -> {k}" for f, k in newk.items()))


if __name__ == "__main__":
    main()
