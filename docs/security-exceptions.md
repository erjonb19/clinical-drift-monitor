# Security exceptions

Deliberate departures from a SHOULD rule in `docs/SECURITY_STANDARDS.md` (Section 2.5). MUST
rules have no exceptions. One line per exception: the rule, the reason, the mitigation, the
date and when it ends or is reviewed.

| Rule | Reason | Mitigation | Date | Ends / review by |
| --- | --- | --- | --- | --- |
| 3.1 "Use the narrowest key the provider offers"; 2.2 secure defaults (least privilege) | Claude Code sessions on the owner's laptop run the Databricks CLI with the owner's personal Databricks admin login, because no scoped service principal exists yet | Every `databricks` command needs the owner's approval; any script that writes to Databricks other than through the `databricks` CLI (for example `scripts/stage_research_job.py`, `scripts/deploy_databricks.py`, `scripts/move_champion.py --apply`) is asked about in chat first, even in auto mode; no credential file is read or printed | 2026-12-03 (owner) | Ends when backlog item 19's service principals exist; review by 2027-03-03 (three months; a date Claude proposed, the owner may change it) |
