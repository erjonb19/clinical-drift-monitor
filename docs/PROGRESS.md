# Progress

One line per finished item from [BACKLOG.md](BACKLOG.md): what changed, and how to check it.
Nothing goes here until the item's "Done when" is met.

## Questions for the owner

Blocked items and decisions waiting on the owner, newest first. Each has a recommendation.

- **S15 (2026-12-04): did the rehearsal's failure email arrive, how many (the task ran three
  times; the incident is in #176), and what was the subject line?** Items 4 and 5 need the alert to
  reach you. Recommendation: check the inbox for 4 December around 05:25 to 05:34 UTC.

- **Phase F (2026-12-04): does governed-clinical-agent's plan note the cohort contract?** You
  reviewed `docs/cohort_contract.md` on 2026-12-04; PLAN.md's Done when also needs that line in
  the agent repo's plan. Recommendation: add one line there, then F is ticked.

Answered on 2026-12-03 and 04 (recorded in `docs/OWNER_STEPS.md` and the backlog items): Phase F
reviewed (half its Done when, above); item 18 restaged (its done note is in #175); item 13, ONNX
dropped and int8 kept for later; item 8, the Gemini-written report counts.

| Date | Item | What changed | How to check |
| --- | --- | --- | --- |
| 2026-12-20 | 15 | Detector quality on staged shifts (GitHub Actions run 50573124682): 39 shift cells and a no-shift control, 200 sequences each; 0 alerts in 25,800 unshifted months; full-strength blur, JPEG and brightness x1.6 found in the first shifted month in at least 90% of sequences; 10% shares and the age mix almost never or never | Read the README's "Detector quality on staged shifts" table; open `results/phase3/detector_quality/results.json`; `pytest tests/test_detector_quality.py` |
| 2026-12-04 | 52 | Briefing facts for six beats, with file pointers, and ten explain-it questions | Read `docs/briefing_facts.md`; open each pointer |
| 2026-12-04 | 51 | Brief for the owner's hand-written incremental load; every table listed with its key and a blank grain line | Read `docs/briefs/incremental_load.md` |
| 2026-12-04 | 50 | Eval report from committed runs only; the Gemini eval (S18) and detector quality (item 15) read pending | Read `docs/EVAL_REPORT.md`; follow each link |
| 2026-12-04 | 49 | Demo walkthrough (three minutes, six scenes), owner step S20 to record it, and a one-page alert guide for a non-technical recipient | Read `docs/demos/walkthrough.md` and `docs/ALERT_GUIDE.md`; run scene 4 and scene 5's commands |
| 2026-12-04 | 48 | README front page: the problem, one diagram, three numbers (the verdict with its run; two pending item 15's run) | Open the README on GitHub; follow each number's link |
| 2026-12-04 | 3 | Champion vs challenger on Databricks (job run 166753628676131, one A10): the challenger gained 6.23 points on held-out Buenos Aires but lost 1.59 on client validation (limit 1.0), so it was not promoted; it is registered as v2 (`decision=rejected`) and the `champion` alias stays on v1 | Read `results/phase3/challenger/decision.json` (`promoted: false`) and `registry/lineage.json`; `pytest tests/test_challenger_job.py` |
| 2026-12-04 | 18 | The monthly job runs the input contract before scoring; on Databricks (rehearsal run 231655495601542, months 2 to 10) each month carries the counts: 1 to 9 of 300 images quarantined as near-duplicates, no spike | Read `input_contract` in `results/phase3/rehearsal/month_02.json` to `month_10.json`; `pytest tests/test_contract.py` |
| 2026-11-25 | 13 | The load test measures CPU per level and names the bottleneck: on a 4-vCPU GitHub runner the champion was CPU-bound at 20 users (3.95 of 4 vCPUs, machine 99.6% busy; the same CPU time at one user was partly not useful work, since throughput doubled); p50 104.2 / 349.5 / 1,052.8 ms, 9.11 / 11.36 / 18.78 images a second | Open `results/phase3/serving/benchmark_champion_cpu.json` and the README's serving section; `pytest tests/test_benchmark.py`; rerun the dispatch-only "Serving benchmark" workflow |
| 2026-11-24 | 23 | `.claude/settings.json` (91 deny rules, from the security audit, the owner's review and the flag-first rules of #150): in a cloud session on 2026-11-24 a flag-first `curl -X POST` and a push to `main` were refused, consistent with its deny rules (the refusal names no rule); `ruff check .` runs without a prompt | In a new session run `/permissions` and look for `Bash(curl -X*)` and `Bash(git push * HEAD:main*)` under deny (not yet reported for a cloud session); `pytest tests/test_claude_settings.py` |
| 2026-11-20 | 1 | A scheduled run of the drift job ran green with no one pressing anything: the rehearsal copy (job 746196917078725) started run 759057427881435 by its schedule at 06:00 UTC and finished `SUCCESS` (a rehearsal, on its own tables) | `results/phase3/rehearsal/run.json`, `month_01.json` and `slo_01.json`; `pytest tests/test_deploy.py -k rehearsal` |
| 2026-11-18 | 21 | `docker compose up` runs the API and a demo client: with the champion bundle, 50 PAD-UFES-20 smartphone photos tripped the drift alarm against 50 test-split images (KS p = 1.41e-13, PSI = 7.66; a demonstration on small batches) | `results/phase3/compose_demo/champion_2026-11-18.json`; the "Compose demo" workflow (run it from the Actions tab); or locally: `python scripts/fetch_champion_bundle.py` then `docker compose up --build --abort-on-container-exit --exit-code-from demo` |
| 2026-11-18 | 6 | CI loads the champion bundle (release asset, SHA-256 checked) and scores 50 public test-split images on every push, failing if more than 20% abstain | `pytest tests/test_champion_smoke.py -rs` (it must pass, not skip); any PR's "quality" job |
| 2026-11-13 | 27 | The API image installs only hashed packages exported from `uv.lock` (`docker/requirements.txt`, CPU torch included) with `--require-hashes --no-deps`; the project is built offline with the hashed setuptools | `pytest tests/test_supply_chain.py -k image`; on any PR, the "image" job builds it and Trivy passes |
| 2026-11-13 | 47 | The public cohort demo, rebooted on `main` by the owner: DuckDB external access off and locked, no error details in the browser, per-session temporary folders and a 50-definition cap, the ISIC client held to its own host with byte caps | `pytest tests/test_cohort.py tests/test_demo.py tests/test_sources.py`; open https://cdm-cohort-demo.streamlit.app/ and build a cohort (counts appear), and in Community Cloud's "Manage app" check the deployed commit is on `main` at or after #98 (2c2adc7) |
| 2026-11-11 | 37 | zizmor (pinned by hash) audits every workflow change and must first catch a planted template injection | The "Workflow audit" job on any PR that touches `.github/workflows/`; `pytest tests/test_supply_chain.py` |
| 2026-11-11 | 46 | The G5 CSV error sheets write formula-like text as text | `pytest tests/test_extract.py -k "spreadsheet or formulas or whitespace"` |
| 2026-11-11 | 45 | The $5 Haiku cap fails closed: a missing or shrunken spend log refuses calls once spending has begun | `pytest tests/test_extract.py -k spend_log` |
| 2026-11-11 | 44 | The API sends security headers, serves no OpenAPI schema, returns only its response models' fields, and logs refusals without an address or body | `pytest tests/test_api.py` |
| 2026-11-11 | 43 | Dependabot alerts, grouped security updates and malware alerts on (owner) | Settings, Code security (owner) |
| 2026-11-11 | 42 | `SECURITY.md` points to GitHub's private vulnerability reporting (on), with no email address | Read `SECURITY.md`; `pytest tests/test_security_md.py` |
| 2026-11-11 | 41 | `.env.example` lists every environment variable the code reads, with no values | `pytest tests/test_env_example.py` |
| 2026-11-11 | 39 | The image scan fails on fixable HIGH findings as well as CRITICAL; the image drops setuptools and applies Debian's security updates to pass | The `image` job's Trivy step on any PR; `pytest tests/test_supply_chain.py` |
| 2026-11-11 | 38 | Dependabot waits 7 days after a release (version updates only) | `pytest tests/test_supply_chain.py`; read `.github/dependabot.yml` |
| 2026-11-11 | 36 | ruff's security rules (`S`) on; asserts outside tests and notebooks became explicit errors | `ruff check .`; read `[tool.ruff.lint]` in `pyproject.toml` |
| 2026-11-11 | 35 | The Docker base image is pinned by digest; Dependabot updates it | Read the `FROM` line in `Dockerfile`; `pytest tests/test_supply_chain.py` |
| 2026-11-11 | 34 | Every `uses:` in the workflows is pinned to a commit SHA with its release in a comment | `grep -rn "uses:" .github/workflows/`; `pytest tests/test_supply_chain.py` |
| 2026-11-11 | 33 | CIFAR-10 batch files are unpickled only after their published MD5 matches | `pytest tests/test_build_benchmarks.py` |
| 2026-11-11 | 32 | The serving bundle refuses a manifest that leaves a checkpoint or detector unhashed, a path-like name or no seeds; the deploy script applies the same check | `pytest tests/test_serving.py` |
| 2026-11-11 | 31 | Every `torch.load` passes `weights_only=True`; torch floor 2.6 | `pytest tests/test_weights_only.py` |
| 2026-11-11 | 30 | Uploads are opened with the JPEG and PNG decoders only; other formats are named and refused before any decoder runs | `pytest tests/test_contract.py` |
| 2026-11-11 | 29 | Images over 50 megapixels are refused from their header, before decoding (silent failure #16) | `pytest tests/test_contract.py tests/test_api.py tests/test_serving.py` |
| 2026-11-11 | 28 | Every workflow's token is read-only by declaration, and no checkout keeps its credentials | `pytest tests/test_supply_chain.py`; read the top of each `.github/workflows/*.yml` |
| 2026-11-11 | 25 | gitleaks scans the whole history on every push and PR (pinned, checksummed, with a planted-key self-test); a pre-commit hook for the laptop | The `Secrets` workflow's run on any PR; `pytest tests/test_supply_chain.py` |
| 2026-11-11 | 24 | Branch protection on `main` (owner): `quality`, `image` and both CodeQL `analyze` checks required | Settings, Branches, `main` (owner) |
| 2026-11-11 | 11 | Supply chain and merge rules: Dependabot, CodeQL, pip-audit with a known-bad self-test, Trivy, and branch protection on `main` (owner) | Read `.github/dependabot.yml` and `.github/workflows/ci.yml`; `pytest tests/test_supply_chain.py` |
| 2026-11-11 | 9 | The change-control plan fits one page and covers serving, monitoring and retraining; the model card adds the input contract, targets and rollback; CI fails if a generated doc is stale or hand-edited | `python scripts/build_docs.py && git diff docs/` (no change); `pytest tests/test_build_docs.py` |
| 2026-11-11 | 40 | `.gitignore` covers the standard's secret and state files | `pytest tests/test_gitignore.py` |
| 2026-11-10 | 22 | Security audit against `docs/SECURITY_STANDARDS.md` (plan only): 0 Critical, 0 High, 5 Medium, 27 Low; items 23 to 47; a proposed `.claude/settings.json` | Read `docs/security-audit-2026-11-10.md` |
| 2026-11-09 | 10 | README "Reviewer feedback" section (date, reviewer role, comment, what changed, link), empty until a real review | Read the README section; `pytest tests/test_readme_feedback.py` |

## Open checks (not results)

| Date | Check | Status |
| --- | --- | --- |
| 2026-11-06 | Did the monthly drift job's first scheduled run (due 1 November 2026, 06:00 UTC) run, and was it green? | **No run.** The owner received no email (inbox, spam and promotions checked). Owner checked the job page on 2026-11-06: **no run on 1 November**; the only run is the manual backfill of 22 October. The cause inferred on 2026-11-06 (the scheduler did not fire) is superseded: the probe's three scheduled fires all ran (next row), and the owner concluded on 2026-11-13 that the miss has another cause. Not found yet; next check: the job's own schedule, pause state, deploy history and run attempts (owner). Evidence under item 1 in BACKLOG.md. |
| 2026-11-07 | Does the Free Edition scheduler start runs at all? Scheduler probe `cdm-scheduler-probe` (job 325029901767432), due at 06:00 UTC on 8, 9 and 10 November 2026 | **Yes, on time.** Owner, 2026-11-13: runs 1038163583722810, 774279266456471 and 786760919533574 were started by the schedule (`PERIODIC`) at 06:00:04 to 06:00:05 UTC on 8, 9 and 10 November, all `SUCCESS` (`results/phase3/scheduler_probe/runs.json`). The manual test run (621176150087695, 7 November) tested the notebook and the email. |
| 2026-11-07 | Can a Free Edition serverless job download ISIC image files? | **Yes, on four runs** (the manual one and three scheduled, `results/phase3/scheduler_probe/runs.json`, with the file's SHA-256). The probe's manual run first read `ISIC_6589782`'s metadata from `api.isic-archive.com` and downloaded the file (2,658,276 bytes) from `isic-archive.s3.amazonaws.com`. |

## LLM spend (the one exception to $0: Claude Haiku, capped at $5 in total)

| Date | Use | Spend | Cumulative |
| --- | --- | --- | --- |
| 2026-10-23 | G5 clinical text extraction: all 85 Haiku calls, dev runs and scoring (`results/research/g5_extraction/score.json`, `llm_calls`, `llm_spend_usd`) | $0.0265 | $0.0265 |
