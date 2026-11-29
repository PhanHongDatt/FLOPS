# FLOPS — collected results

Light result files of every Kaggle session, gathered from `kaggle/output/` by

```bash
python scripts/collect_results.py      # rebuilds this folder; safe to re-run
```

Built 2026-11-29: 86 session folders, 105 runs, 13 distinct partition manifests, about 66 MB.
Nothing is filtered: failed, invalid and negative runs are kept, with their registry status next to the numbers
(CLAUDE.md §16, §20).

Only `summary/` and this README are in git; `sessions/` and `partitions/` are local copies (gitignored), rebuilt by the
script from `kaggle/output/`.

## Layout

```text
artifacts/results/
  summary/
    runs_summary.csv          one row per run (see columns below)
    round_metrics_all.csv     every evaluated round of every run, long format
    sessions.csv              one row per session folder: slug, run count, registry ids/status/result
  sessions/<session>/
    flops-<slug>.log          Kaggle session log
    runs/<run>/               config.yaml, environment.json, eval_protocol.json, metrics.csv,
                              per_class_metrics.csv, round_metrics.csv, fit_metrics.csv,
                              aggregation_trace.yaml, README.md, run.log, mlflow_run.json
    diagnostics/              exported csv/json/md/yaml/png of diagnostic sessions (files up to 5 MB)
  partitions/<sha12>.yaml     partition manifests, stored once per content hash
                              (runs_summary.partition_sha12 points here)
```

Session folders keep the local download names: a `_g` suffix means the session ran on the goshihayashi account;
`s8c_g_v1_invalid` is kernel version 1 of s8c_g (failed-technical, kept as a negative record).

## runs_summary.csv columns

| Column | Meaning |
|---|---|
| `session`, `session_id` | local folder, key in `kaggle/sessions.yaml` |
| `run`, `arm`, `run_class`, `seed`, `partition` | parsed from the run folder name |
| `model`, `imgsz`, `num_clients`, `num_rounds` | from `config.yaml` |
| `partition_sha12` | file name in `partitions/` |
| `last_round`, `rounds_evaluated` | rounds present in `round_metrics.csv` |
| `<metric>_mean_r10_r20` | mean of rounds 10 and 20 (the primary reading, ADR-033); empty if either is missing |
| `<metric>_last` | value at the last evaluated round |
| `precision_<cls>_last`, `recall_<cls>_last` | at the operating confidence 0.25, last round |
| `registry_status`, `registry_id`, `registry_deviation` | matching entries of `research/experiment_registry/registry.yaml` |

## Reading notes

- **Check `registry_status` and `registry_deviation` before using a number.** Examples: S10 (`s10_g`) has invalid
  on-Kaggle val metrics except motorcycle; S19/S20 runs are failed-technical; S31a is failed-valid.
- If `registry_id` holds several ids joined by ` | `, the run could not be tied to one entry automatically; read the
  ids. `s1` (smoke) has no registry entry.
- `config.yaml` stores the base `lr0` (0.01). The `*clr01` arms (A0clr01, A1clr01, FedProxclr01) train
  at lr0 × 0.1; the scale comes from the arm preset in `scripts/run_fl_experiment.py`, not from `config.yaml`.
- Interpretation and statistical readings live in the ADRs (for the current work, ADR-040), not here.

## Not copied (still in kaggle/output/)

Round checkpoints (`checkpoint/*.npz`), `.pt` weights, client label/image folders, `coco_view/`, zips, large
per-detection dumps (ADR-040 `dumps/`, s33e/s34e/s37e feature files). The ADR-040 round-20 checkpoints are also on
the private Kaggle datasets `phdatt/flops-ckpt-r20-adr040` and `phdatt/flops-ckpt-r20-r1`.
