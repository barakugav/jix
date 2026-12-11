#!/usr/bin/env bash
# Keep a running bug-hunt workflow's progress off this machine.
#
# A cloud container can die at any time, and with it the workflow's resume journal (under
# ~/.claude) and every file the run has not committed yet. Started in the background next to a
# workflow, this pushes a WIP commit every <interval> seconds (default 300) that holds:
#   - the given repo paths (e.g. bug-hunt/runs/<run> for findings/*.md and Python repros, or
#     bug-hunt/context for a bug-hunt-map run, whose agents write the docs directly);
#   - bug-hunt/runs/<name>/checkpoint/: the gzipped journal of every workflow run whose agent
#     prompts mention "Run id: <name>" (each finished agent's result: hunters, dedup, verifiers),
#     and the run's Rust repros, which live in the gitignored jix/tests/ until the report stage.
# It commits only those paths (other staged changes are left alone), pushes the current branch,
# and does nothing when nothing changed. After a crash, rebuild the finished agents from the
# pushed journal with tools/seed_from_journal.py and relaunch with `seed` (see README.md).
# The WIP commits are squashed away when the run is folded into the report; delete checkpoint/
# when the run's raw output is committed.
#
# Usage: bash bug-hunt/tools/checkpoint.sh <name> <interval-s> <repo path>... &
# Stops after 8 h, or when killed. $CHECKPOINT_TRAILER, if set, ends each commit message.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
NAME=$1
INTERVAL=${2:-300}
shift 2
PATHS=("$@")
RS=$(echo "$NAME" | tr 'A-Z' 'a-z' | sed 's/[^a-z0-9]\{1,\}/_/g')
CP="bug-hunt/runs/$NAME/checkpoint"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
END=$(( $(date +%s) + 8 * 3600 ))

snapshot() {
    # Workflow journals of this run: dirs with an agent prompt naming the run id.
    # (The prompt is in the first lines of each agent transcript; only recently active runs.)
    find "$HOME"/.claude/projects/*/*/subagents/workflows -maxdepth 1 -name 'wf_*' -mmin -720 2>/dev/null |
    while read -r d; do
        [ -f "$d/journal.jsonl" ] || continue
        hit=0
        for f in "$d"/agent-*.jsonl; do
            head -n 3 "$f" 2>/dev/null | grep -q "Run id: $NAME\b" && { hit=1; break; }
        done
        if [ "$hit" = 1 ]; then
            id=$(basename "$d")
            mkdir -p "$CP"
            if [ ! -f "$CP/$id.jsonl.gz" ] || [ "$d/journal.jsonl" -nt "$CP/$id.jsonl.gz" ]; then
                gzip -9 -n -c "$d/journal.jsonl" > "$CP/$id.jsonl.gz.tmp" && mv "$CP/$id.jsonl.gz.tmp" "$CP/$id.jsonl.gz"
            fi
        fi
    done
    # Rust repros still in jix/tests/ (gitignored there).
    for f in jix/tests/repro_"$RS"__*.rs; do
        [ -f "$f" ] || continue
        mkdir -p "$CP/tests"
        cmp -s "$f" "$CP/tests/$(basename "$f")" || cp "$f" "$CP/tests/"
    done
    # Only paths that exist and hold files: git rejects a pathspec that matches nothing.
    local P=() p
    for p in "$CP" "${PATHS[@]}"; do
        [ -n "$(find "$p" -type f -print -quit 2>/dev/null)" ] && P+=("$p")
    done
    [ "${#P[@]}" -gt 0 ] || return 0
    git add -A -- "${P[@]}" || return 1
    if git diff --cached --quiet -- "${P[@]}"; then
        return 0
    fi
    git commit -q --no-verify -m "bug-hunt: WIP checkpoint of $NAME ($(date -u +%H:%M) UTC)

${CHECKPOINT_TRAILER:-}" -- "${P[@]}" || return 1
    for i in 1 2 3 4; do
        git push -q origin "HEAD:refs/heads/$BRANCH" && { echo "$(date +%H:%M) pushed $(git rev-parse --short HEAD)"; return 0; }
        sleep $(( 2 ** i ))
    done
    echo "$(date +%H:%M) push failed"
}

while [ "$(date +%s)" -lt "$END" ]; do
    snapshot || echo "$(date +%H:%M) checkpoint failed (see the git error above); retrying next round"
    sleep "$INTERVAL"
done
