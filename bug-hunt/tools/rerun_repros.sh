#!/bin/bash
# Re-run a run's repros by hand (step 5 of "After a run" in bug-hunt/README.md).
#
# Usage: bash bug-hunt/tools/rerun_repros.sh <repros dir> [i686 test names...] > log 2>&1
#   e.g. bash bug-hunt/tools/rerun_repros.sh bug-hunt/runs/<run>/repros repro_<slug>__f003
#
# Each repro_*.rs is copied into jix/tests/, run once (on i686 through tools/cargo-i686 when its
# name is listed), and deleted; only the result lines are printed. Each F*.py / K*.py runs from a
# scratch directory with the venv's python -I. Build output of the copied tests is deleted at the
# end. Run it from anywhere inside the repo, one run at a time: it shares jix/target.
set -u
ROOT=$(git rev-parse --show-toplevel)
R=$(cd "$1" && pwd); shift
I686=" $* "
FILTER='^error|test result|panicked|FAILED|passed|failed|assert|Err|left|right'
cd "$ROOT"
names=()
for f in "$R"/repro_*.rs; do
  [ -e "$f" ] || continue
  n=$(basename "$f" .rs); names+=("$n"); echo "=== $n"
  cp "$f" "jix/tests/$n.rs"
  if [[ "$I686" == *" $n "* ]]; then
    timeout 1500 bug-hunt/tools/cargo-i686 test -q --manifest-path jix/Cargo.toml --all-features \
      --test "$n" -- --nocapture --test-threads=1 2>&1 | grep -E "$FILTER" | head -30
  else
    timeout 1200 cargo test -q --manifest-path jix/Cargo.toml --all-features \
      --test "$n" -- --nocapture --test-threads=1 2>&1 | grep -E "$FILTER" | head -30
  fi
  rm -f "jix/tests/$n.rs"
done
PYDIR=$(mktemp -d)
for f in "$R"/F*.py "$R"/K*.py; do
  [ -e "$f" ] || continue
  echo "=== $(basename "$f")"
  (cd "$PYDIR" && timeout 900 "$ROOT/.venv/bin/python" -I "$f" 2>&1 | tail -12; echo "exit=${PIPESTATUS[0]}")
done
rm -rf "$PYDIR"
for n in "${names[@]}"; do
  find jix/target target-i686 -name "*$n*" -prune -exec rm -rf {} + 2>/dev/null
done
echo ALLDONE
