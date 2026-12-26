"""Rebuild a bug-hunt run's finished agents from its workflow journal(s), as the `seed` argument.

The Workflow tool can resume a run (`resumeFromRunId`) only from the session directory that
holds its journal. When the machine died and took that directory with it, take the journal that
tools/checkpoint.sh pushed (bug-hunt/runs/<run>/checkpoint/wf_*.jsonl.gz) and turn it into a seed:

    python3 bug-hunt/tools/seed_from_journal.py bug-hunt/runs/<run>/checkpoint/*.jsonl.gz > seed.json

then relaunch bug-hunt.js with the run's saved arguments (bug-hunt/runs/<run>/args.json) plus
`"seed": <the contents of seed.json>`. Each agent whose label is in the seed (hunt:<unit>,
dedup, verify:<F-id>, verify2:<F-id>, report) returns its recorded result instead of running
again; the workflow only trusts the dedup, verify and report entries when every stage before
them came from the seed too, so the F-ids line up. Journals are read in the order given; a later
result for the same label wins. Prints a summary of what it found to stderr.
"""

import gzip
import json
import sys


def read_lines(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def main(paths):
    labels = {}  # journal key -> label, from the "started" entries
    seed = {}
    for path in paths:
        for e in read_lines(path):
            if e.get("type") == "started":
                labels[e["key"]] = e.get("label")
            elif e.get("type") == "result":
                label = e.get("label") or labels.get(e["key"])
                if label and e.get("result") is not None:
                    seed[label] = e["result"]
    json.dump(seed, sys.stdout)
    started = set(labels.values())
    print(f"{len(seed)} finished agents: {', '.join(sorted(seed))}", file=sys.stderr)
    missing = sorted(lbl for lbl in started if lbl and lbl not in seed)
    if missing:
        print(f"started but not finished (they run again): {', '.join(missing)}", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
