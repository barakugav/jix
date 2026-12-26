# Known issues

Issues already reported and still open, or deliberately left as-is. Hunters skip these; the dedup
stage drops findings that match one. Add an entry when you triage a finding (open, won't fix,
intended) so later runs do not report it again. When an issue is fixed, re-run its repro, then
remove the entry (or mark it `fixed in <commit/PR>` until the next consolidation): a fixed issue
that comes back is a regression and should be reported again.

IDs are stable and never reused: K1-K183 were assigned by the 2026-10/11 scans, K184-K200 by the
two scans of #106 / #107, K201-K241 by the nine 2026-12 scans of #108-#129, and K242-K284 by the
fix-check runs 2026-12-25-fixcheck-1 / -2 and the scans 2026-12-25-scan-135-1 to -5 at main
e74c976 (#135). The fixed ones were dropped when the scans were consolidated into `report/` (last
at main e74c976, #135, which dropped the 45 items found fixed there: see `report/REPORT.md`
section 7), so the next new entry is K285.

Format: one entry per issue.

```
## K<n>: <one-line title>
- Status: open | fixed in <commit/PR> | wont-fix | intended - <why>
- Location: <file:line>
- Notes: <what exactly is known; which triggers are covered>
```
