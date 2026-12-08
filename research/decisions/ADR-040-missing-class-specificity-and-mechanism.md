# ADR-040: missing-class specificity and mechanism, reading rules fixed before the next runs

**Date:** 2026-11-24
**Status:** accepted (rules fixed; runs planned)
**Scope:** feasibility-gate / evaluation (CLAUDE.md §6 H1, §11, §20, §22)

## Context

Evidence that already exists (seen before this ADR, so it is context, not a test):

- On YOLO11s, KD adds little once cosine round LR and client RFS are in: P4 − P4noKD = +0.003 mAP50, +0.008 AP50 bus
  (ADR-019 addendum, rule fixed at commit `736e76d` before the result commit `1ba0853`).
- On YOLO11s, P4noKD does not shrink the bus gap. The ideal − missing gap is +0.056 for P4noKD and +0.031 for FedAvg
  (S13, commit `0349d76`): the gain is general, not missing-class specific.
- On YOLO11m, the AP50 bus gap is 0.017 for FedAvg (3 seeds; per-seed +0.026 / +0.010 / +0.015) and 0.038 for
  P4t1 (2 seeds). The relative gaps are 3.4 % and 5.9 %.
- On YOLO11s 640 px (`s1b5_bus_3k_moto`, RFS t = 0.5, seed 42, r20), D1 on P4noKD (S14) splits the loss of 269 bus TP (missing vs ideal) into confused car + truck +164,
  missed +140, low score −34. Loss is mainly confusion and misses, not low scores.
- On YOLO11m, P4t1 r20 seed 42 (s30e dumps): bus recall at precision ≥ 0.7 drops by 0.049, and recall at conf 0.25
  drops by 0.099. The best-F1 threshold moves 0.375 → 0.237, so about half of the operating-point loss is a score
  shift and about half is a ranking loss.

The baselines so far use the default FedAvg recipe. Ours (P4t1) also differs from them in cosine LR and RFS, so
"Ours beats FedAvg" does not isolate the teacher or KD.

## Decision

### 1. Primary metric

**Relative AP50 bus gap** `g = (AP_ideal − AP_missing) / AP_ideal`, computed per seed with the same seed in both
scenarios (`s1b5_pooled_3k_allmoto_seed42` vs `s1b5_bus_3k_allmoto_seed42`).

- Rounds: mean of rounds 10/20 (ADR-033 rule, unchanged).
- Round 20 alone is reported next to it in the main table, not in an appendix.

### 2. Comparisons

| Question | Method | Reference |
|---|---|---|
| Is the recipe missing-class specific? | FedAvg + cosine + RFS t = 1.0 (P4noKD, YOLO11m) | FedAvg (A0c) |
| Does KD add anything? | P4t1 | P4noKD |
| Does the frozen COCO teacher beat the received global teacher? | P4t1 | FedNTD + cosine + RFS |
| Is the default baseline weak? | FedAvg, lower lr0 | FedAvg (A0c) |

### 3. Reading zones (fixed now)

Let `d = mean(g_ref) − mean(g_method)` over seeds. Let `t95 = 2.776 × sqrt(s_ref²/n_ref + s_method²/n_method)`
(t with 4 df; Welch form).

| Zone | Condition | Wording allowed |
|---|---|---|
| Specific | `d > t95` **and** `g_method < g_ref` in every seed | "reduces the missing-class gap" |
| Contradicted | `mean(g_method) ≥ mean(g_ref)` | "not missing-class specific" |
| Inconclusive | otherwise | descriptive only; no claim either way |

- **Power limit, stated before the runs:** on `s5moto`, YOLO11m FedAvg has an absolute gap of 0.017 with a per-seed
  SD of about 0.008. With 3 seeds per arm, `t95` is about 0.018 absolute (about 3.5 % relative). A method that
  removes the whole gap only just reaches it.
- So on `s5moto`, "specific" is close to unreachable, and most outcomes will read "inconclusive" or "contradicted".
- **Replication scenario:** `s1b5_bus1` (bus on 1 of 5 clients; YOLO11s FedAvg gap 0.047, seed spread ≤ 0.004,
  ADR-022) is the replication scenario. Run it on YOLO11m only if the 4090 budget allows; until then, specificity
  claims are limited to the "contradicted" side.
- **Single-seed runs** (R1–R3 below) are read only for differences above 0.03 absolute (about 6 × the YOLO11s seed SD).
  Smaller differences are descriptive.

### 4. Mandatory secondary metrics (every run, both scenarios, rounds 10 and 20)

- **D1 bus table** (S14 form, conf 0.25, IoU 0.5): tp, confused_car, confused_truck, missed, low_score, fp. The
  missing − ideal excess is reported per category.
- **Truck FP split:** background, on a bus GT, on a car GT.
- **Bus recall at precision ≥ 0.7 and ≥ 0.8**, and the per-class best-F1 threshold, from the val prediction dumps.
- **Mean bus score** on bus GT boxes.

### 5. Mechanism reading (fixed now)

Let `L` be the bus TP lost from ideal to missing (D1, conf 0.25).

| Reading | Condition |
|---|---|
| Confusion and misses | confused_car + confused_truck + missed excess ≥ 2/3 of L |
| Score shift | low_score excess ≥ 1/2 of L, **or** the drop in recall at P ≥ 0.7 is < 1/3 of the drop in recall at conf 0.25 |
| Mixed | neither |

Read FedAvg YOLO11m first (3 seeds; a reading holds when 2 of 3 seeds agree). The YOLO11s P4noKD result (S14) is
reported as YOLO11s, not merged with it.

### 6. Framing switch (fixed now)

- If P4noKD (YOLO11m) is "contradicted" or "inconclusive", the thesis presents the recipe (COCO head + cosine LR + RFS
  ± KD) as a **general FL fine-tuning recipe**. H1 (the missing-class effect on FedAvg) is a characterised phenomenon.
- No sentence may say the recipe "solves" or "reduces" missing-class degradation.
- The "forgetting pretrained knowledge" framing may be used only with its own evidence. That means AP below round 0
  under the plain recipe (S38d: 0.459 < 0.486), and the matching numbers under the recipe, reported per class.

## Run order

| # | Run | Where | Estimate |
|---|---|---|---|
| D | Diagnostic (round 20 only): D1 + truck FP + PR dumps for A0c (3 seeds × 2 scenarios) and P4t1 (2 seeds × 2), and D1 + bus score for P4noKD YOLO11s (S12c, S13c; labelled YOLO11s) | Kaggle, one session | 1–2 h |
| R1 | P4noKD YOLO11m t = 1.0, both scenarios, seed 42 | 4090 | about 6–7 h each |
| R2 | FedNTD + cosine + RFS, missing, seed 42 | 4090 | about 10 h |
| R3 | FedAvg lr0 lower, missing, seed 42 | 4090 | about 5.5 h |
| R4 | P4t1 seed 2024, both scenarios (s38e/f) | 4090 | about 10 h each |

Deferred: s38g (P4t1 centralized, likely over the Kaggle session limit) and more FedNTD seeds. No new technique
(class-wise aggregation, rho loss) before R1–R3 are read.

## Evidence

- `[ENGINEERING]` zones and thresholds above are choices of this project, fixed before the runs. They are not a
  literature standard.
- `[LITERATURE]` FedNTD (Lee et al., NeurIPS 2022); RFS (Gupta et al., CVPR 2019).
- `[YOLO-DOC]` evaluator: Ultralytics 8.3.253 `val()`, conf 0.001, NMS IoU 0.7, multi-label, max_det 300 (ADR-034).

## Related ADRs

ADR-019 (P4noKD rule), ADR-022 (severity), ADR-026 (centralized), ADR-033 (main config), ADR-034 (evaluator),
ADR-037/038 (head-only fixes), ADR-039 (baselines).

## Addendum 2026-11-24 (before any s40d result is read)

Changes sections 3 and 5 after review. s40d has not been pushed when this is committed.

**A1. Primary scenario for specificity.** Bus on 1 of 5 clients (`s1b5_bus1`) replaces `s5moto` as the primary
scenario for any specificity claim; `s5moto` becomes secondary.
- Already seen, YOLO11s 640, AP50 bus ideal − bus1 per seed: FedAvg 0.041 / 0.053, P4noKD 0.079 / 0.069
  (ADR-022 data). The section 3 statement "seed spread ≤ 0.004" referred to AP levels; the per-seed gap SD is
  about 0.009.
- YOLO11m has no bus1 partition yet. One with every motorcycle image (as `s5moto`) has to be built and checked
  before runs on it.

**A2. Threshold by formula, per scenario.** `t95 = t(0.975, df) × sqrt(s_ref²/n_ref + s_m²/n_m)`.
- `s` is the observed SD of per-seed gaps in that scenario.
- `df` is Welch-Satterthwaite.
- With `n_m = 1`, use `s_m = s_ref`.
- The 0.018 of section 3 is this formula for `s5moto` with 3 + 3 seeds, not a fixed constant.

**A3. Two references.**

| Reference | What it is | Used to judge |
|---|---|---|
| R0 | FedAvg default (A0c) | recipe vs default FedAvg |
| R1 | FedAvg + cosine + RFS t = 1.0 (P4noKD) | KD, frozen teacher, and any claim about Ours beyond the recipe |

**A4. Zones renamed and made symmetric.** `d = mean(g_ref) − mean(g_m)`.

| Zone | Condition |
|---|---|
| Specific | `d > t95` and `g_m < g_ref` in every seed |
| Opposite | `−d > t95` and `g_m > g_ref` in every seed |
| Not supported | otherwise. This replaces "contradicted"; it only means no evidence either way. |

**A5. Mechanism definitions (section 5 made exact).**

D1 for target bus: strong = conf ≥ 0.25, candidate = conf ≥ 0.001, match = IoU ≥ 0.5 (`decompose_image`). The
categories are assigned in this order:

| Category | Rule |
|---|---|
| tp | a strong bus box matches the GT |
| confused_X | else, the highest-scoring strong box of another class X matches |
| low_score | else, a bus candidate below 0.25 matches |
| missed | none of the above |

- **NMS mode.** The primary mode is multi-label NMS (`--multi-label`), which matches the global evaluator (ADR-034).
  Top-1 NMS is reported for comparison with S14. Top-1 NMS hides a bus score that sits under a higher class on the
  same box, so it moves GTs from low_score to confused_X. S14 was top-1, and its categories are read with this caveat.
- **Excess.** `e_k = count_missing − count_ideal` per category, and `L = tp_ideal − tp_missing`. A category's share
  is `max(e_k, 0) / Σ_j max(e_j, 0)`, over the GT categories only. Negative excesses are reported but not netted.

Reading:

| Reading | Condition |
|---|---|
| Confusion + misses | share(confused_car + confused_truck + missed) ≥ 2/3 |
| Score shift | share(low_score) ≥ 1/2, **or** the bus recall at precision ≥ 0.7 drops by < 0.02 while the recall at conf 0.25 drops by ≥ 0.05 |
| Mixed | both readings hold, or neither |

**A6. Single-seed rule.** The 0.03 threshold comes from the YOLO11s FedAvg per-seed gap SD of about 0.009. The SD of
a difference of two single-seed gaps is about 0.009 × √2 ≈ 0.013; 0.03 is about 2.3 × that. It is a heuristic,
not a test.

**A7. Fixed partition.** Every seed uses the same partition, so seed SDs measure training noise only, not partition
variability.

**A8. s40d reporting.** Every s40d number is labelled round 20 (not the primary mean of rounds 10/20). Results go
into the registry under S40D with the file they come from.

## Result s40d (round 20, read 2026-11-25 with `scripts/adr040_read_s40d.py`)

Sanity check: top-1 D1 for P4noKD YOLO11s s5 reproduces S14 exactly (tp 565, car 264, truck 179, low 154,
missed 435, fp 131).

**Mechanism reading by the A5 rule (FedAvg YOLO11m, multi-label, primary):** **confusion + misses**, 3 of 3 seeds.
- The share of confused + missed is 0.80 / 0.84 / 1.00; the share of low_score is 0.20 / 0.16 / 0.00.
- The confusion is mainly bus → car (+251 / +306 / +238).
- The score-shift alternative fails narrowly: bus recall at precision ≥ 0.7 drops by 0.040 / 0.028 / 0.041, against
  the < 0.02 the rule needs.
- YOLO11s FedAvg and P4noKD (s5 and bus1, seed 42) read the same way (share 0.79–1.00).
- Top-1 NMS moves GTs from low_score to missed, not to confused, so the S14 reading stands.

**Descriptive, not part of the rule.** The threshold-free bus metrics of FedAvg (dumps, ideal → missing):

| Seed | best-F1 threshold | best F1 | recall at best F1 | recall at conf 0.25 |
|---|---|---|---|---|
| 42 | 0.379 → 0.039 | 0.538 → 0.517 | 0.487 → 0.468 | 0.533 → 0.203 |
| 123 | 0.503 → 0.056 | 0.524 → 0.513 | 0.426 → 0.420 | 0.513 → 0.236 |
| 2024 | 0.395 → 0.022 | 0.527 → 0.513 | 0.463 → 0.496 | 0.517 → 0.217 |

- So most of the recall loss at conf 0.25 is recovered by a per-class threshold. The bus scores of FedAvg drop about
  10× while their ranking is mostly kept.
- At conf 0.25, D1 files such a GT under confused_car, because a car box on it scores ≥ 0.25 while its bus score is
  below 0.25. D1 at a fixed threshold cannot separate "ranked below car" from "lost".
- The rule's verdict stands as fixed. The calibration component is reported as a descriptive finding.
- Any criterion built on it is post hoc and must be labelled so.

**Ours (P4t1), 2 seeds:**
- Mixed by the rule: the low_score share is 0.54 at seed 42 and 0.28 at seed 123.
- From the earlier dump (seed 42), the best-F1 threshold moves 0.375 → 0.237 and best F1 0.631 → 0.600. Ours keeps
  the bus scores up (smaller score shift than FedAvg) but loses more ranking (F1 −0.031 against −0.011 to −0.021
  for FedAvg).

**Truck FP of Ours** (multi-label, as the evaluator):
- 2,305 / 2,137 in the missing scenario and 2,234 / 2,113 in the ideal one, so it is not a missing-class effect.
- 60 % of them sit on car GTs (1,390 / 1,243).
- Under top-1 NMS the truck FP of Ours falls to 1,355 / 1,260, below FedAvg ideal (1,556–1,659). Most of the excess
  is a second truck label on car boxes.
- FedAvg makes the opposite error: truck GT confused as car, 1,222–1,412 against 429–451 for Ours.
- The missing scenario adds about +240 truck FP on bus GTs for Ours (533 against 293); there is no consistent
  increase for FedAvg.

## Addendum A9 2026-11-25: R1-R3 arms, bus1 partition for YOLO11m, per-class thresholds (before R1-R3 run)

**Arms** (`scripts/run_fl_experiment.py`, unit-tested to differ from their reference in one component):

| Run | Arm | Definition |
|---|---|---|
| R1 | `P4noKDt1` | P4t1 without KD (COCO head + cosine round lr + client RFS t = 1.0) |
| R2 | `A5cLRt1` | `P4noKDt1` with FedNTD (teacher = received global model) |
| R3 | `A0clr01` | A0c at lr0 × 0.1 (0.001). The factor is fixed here, before any run. |

**bus1 partition for YOLO11m.** `configs/partition/s1b5_bus1_3k_allmoto_seed42.yaml` re-deals the 15,000
`s5moto` images, with bus only on C4 and truck absent on C3. It is built in notebook 05 (scenario `s5motobus1`)
with assertions. Checked locally from `det_20/det_train.json`:
- Box totals equal the reference (car 155,477, bus 2,657, truck 6,450, motorcycle 3,002).
- Per client: C0–C2 bus 0; C3 bus 0 and truck 0; C4 bus 2,657, truck 2,415, motorcycle 828. The other clients hold
  truck 1,338–1,349 and motorcycle 478–648.
- C4 holds more truck than the others because bus images often hold trucks. This is reported, not corrected.
- The ideal pair is `s5motopooled`. A0c already has 3 seeds on it.

**Per-class thresholds (descriptive, round 20).** `scripts/adr040_class_thresholds.py` tunes the threshold on one
half of the val images and applies it to the other half (two-fold cross-fit). Bus F1, ideal / missing:

| Arm | Seed | Fixed conf 0.25 | Per-class threshold |
|---|---|---|---|
| FedAvg | 42 | 0.523 / 0.330 | 0.531 / 0.515 |
| FedAvg | 123 | 0.513 / 0.371 | 0.518 / 0.512 |
| FedAvg | 2024 | 0.516 / 0.349 | 0.520 / 0.510 |
| P4t1 | 42 | 0.611 / 0.599 | 0.629 / 0.591 |

- With per-class thresholds, the FedAvg bus F1 gap shrinks from 0.14–0.19 to 0.006–0.016.
- P4t1's gap is 0.038.
- P4t1 is still ahead of FedAvg on bus F1 in the missing scenario: +0.08 with per-class thresholds, against +0.25 at
  conf 0.25.
- From now on, operating-point comparisons report per-class cross-fit thresholds next to conf 0.25.

## Result R1 (s41a/b, 2026-11-26)

`P4noKDt1`, YOLO11m 960, seed 42, `s5moto` / `s5motopooled`. Runs took 7.3 h and 8.2 h (P4t1 about 10 h).
AP50, mean of rounds 10/20 (round 20 in brackets).

| Arm | Seed | bus missing | bus ideal | abs gap | rel gap | motorcycle missing / ideal | mAP50 missing / ideal |
|---|---|---|---|---|---|---|---|
| A0c | 42 / 123 / 2024 | 0.479 / 0.498 / 0.498 | 0.506 / 0.508 / 0.513 | 0.027 / 0.010 / 0.015 | 0.053 / 0.020 / 0.029 (r20 0.022 / 0.031 / 0.020) | 0.325 / 0.351 (s42) | 0.524 / 0.544 (s42) |
| P4noKDt1 | 42 | 0.611 (0.633) | 0.630 (0.649) | 0.019 | 0.030 (r20 0.025) | 0.483 / 0.469 | 0.639 / 0.641 |
| P4t1 | 42 / 123 | 0.602 / 0.601 | 0.638 / 0.642 | 0.036 / 0.041 | 0.056 / 0.064 (r20 0.046 / 0.055) | 0.523 / 0.530 (s42) | 0.642 / 0.656 (s42) |

**Reading (sections 3, A3, A4, A6).**
- R1 against R0 (A0c), bus gap: d = 0.017 − 0.019 = −0.002 absolute (relative +0.004). **Not supported** either way.
  The recipe without KD keeps the FedAvg-sized gap while lifting bus AP50 by about 0.13 in both scenarios.
- KD effect (P4t1 − P4noKDt1, seed 42, single-seed rule 0.03):
  - motorcycle +0.040 (missing) and +0.061 (ideal): above 0.03, in line with ADR-023 on YOLO11s.
  - bus −0.009 (missing), +0.008 (ideal); gap 0.036 against 0.019 (+0.017). Below 0.03: descriptive only.
  - truck −0.017 (missing), −0.007 (ideal); car equal; mAP50 +0.003 (missing), +0.015 (ideal).
- So, on this seed, the gain over FedAvg on bus comes from the recipe (COCO head + cosine + RFS t = 1.0). KD adds
  motorcycle AP, not missing-class bus AP.

**Descriptive, operating point at conf 0.25 (round 20, from round_metrics).** Bus recall, missing / ideal: A0c
0.205 / 0.463, P4noKDt1 0.413 / 0.575, P4t1 0.486 / 0.573. Without KD the bus recall drop is 0.162 against 0.087
with KD, while AP50 is equal. This points at KD keeping bus scores up (calibration), not ranking. It is not a reading:
D1 and the per-class cross-fit thresholds for R1 need its checkpoints (section 4, A9) and are still to run.

### R1 secondary metrics (s41e, round 20)

D1 bus, multi-label (top-1 in brackets), missing − ideal excess, seed 42:

| Arm | TP lost | confused car | confused truck | low score | missed | conf + miss share | A5 reading |
|---|---|---|---|---|---|---|---|
| A0c | 528 | 251 | 87 | 106 | 85 | 0.80 | confusion + misses |
| P4noKDt1 | 293 (285) | 122 | 59 | 79 | 33 | 0.73 (0.93) | confusion + misses |
| P4t1 | 158 | 19 | 39 | 85 | 15 | 0.46 | mixed |

- P4noKDt1 score-shift rule: R@P0.7 drop 0.573 → 0.531 = 0.042 (needs < 0.02). Not met.
- Bus best-F1 threshold, ideal → missing: A0c 0.38 → 0.04, P4noKDt1 0.41 → 0.12, P4t1 0.375 → 0.237.

Per-class cross-fit F1 (A9), ideal / missing:

| Arm | bus @0.25 | bus @class thr | motorcycle @class thr | truck @class thr |
|---|---|---|---|---|
| A0c | 0.523 / 0.330 | 0.531 / 0.515 | 0.449 / 0.428 | 0.548 / 0.522 |
| P4noKDt1 | 0.608 / 0.571 | 0.632 / 0.597 | 0.571 / 0.560 | 0.626 / 0.628 |
| P4t1 | 0.611 / 0.599 | 0.629 / 0.591 | 0.596 / 0.600 | 0.618 / 0.613 |

Truck FP (multi-label), missing / ideal: P4noKDt1 1,130 / 1,840 (on car GTs 449 / 905, on bus GTs 337 / 269);
P4t1 2,305 / 2,234 (on car 1,390 / 1,482, on bus 533 / 293).

Reading (single seed, descriptive except the A5 line):
- Without KD the bus loss reads like FedAvg (confusion + misses), at about half the size. KD moves it to "mixed".
- At per-class thresholds, bus F1 is the same with and without KD (0.597 / 0.591 missing; 0.632 / 0.629 ideal).
  KD's bus benefit at conf 0.25 (+0.028 missing) is a score-level (calibration) effect, not a ranking one.
- KD keeps a motorcycle gain at per-class thresholds (+0.025 to +0.040), as in AP50.
- Most truck FP on car GTs comes with KD (about 1,400 against 450–900 without it). Truck F1 is 0.005–0.015 lower
  with KD.

## Result R2, R3 (s41c, s41d, 2026-11-28)

Missing scenario (`s5moto`) only, YOLO11m 960, seed 42, AP50 mean of rounds 10/20. Runs took 9.04 h (R2) and 5.35 h (R3).

| Arm | mAP50 | car | bus | truck | motorcycle | bus recall / precision r20 | truck FP r20 |
|---|---|---|---|---|---|---|---|
| A0c (FedAvg) | 0.524 | 0.781 | 0.479 | 0.510 | 0.325 | 0.205 / 0.860 | 851 |
| R3 A0clr01 (FedAvg, lr0 0.001) | 0.604 | 0.793 | 0.569 | 0.579 | 0.475 | 0.389 / 0.778 | 1,109 |
| A5c (FedNTD) | 0.547 | 0.785 | 0.496 | 0.504 | 0.402 | 0.390 / 0.730 | 2,426 |
| R2 A5cLRt1 (FedNTD + cosine + RFS) | 0.633 | 0.822 | 0.588 | 0.618 | 0.502 | 0.497 / 0.765 | 2,613 |
| R1 P4noKDt1 | 0.639 | 0.821 | 0.611 | 0.639 | 0.483 | 0.413 / 0.844 | 1,358 |
| P4t1 (Ours) | 0.642 | 0.821 | 0.602 | 0.622 | 0.523 | 0.486 / 0.768 | 2,758 |

**Reading (section 2 questions, single-seed rule 0.03).**
- *Is the default baseline weak?* **Yes.** R3 − A0c: mAP50 +0.080, bus +0.090, truck +0.069, motorcycle +0.150, all
  above 0.03. lr0 0.01 is too high for fine-tuning from COCO. About two thirds of Ours' mAP50 lead over A0c (0.118)
  is reached by lowering lr0 alone. Ours − R3: mAP50 +0.038, bus +0.033, truck +0.043, motorcycle +0.048 (just above
  0.03).
- *Does the frozen COCO teacher beat the received global teacher?* **Not supported.** P4t1 − R2: mAP50 +0.009, bus
  +0.014, truck +0.004, motorcycle +0.021, all below 0.03.
- *Does FedNTD add to the recipe?* R2 − R1: mAP50 −0.006, bus −0.023, motorcycle +0.019. Below 0.03; descriptive.
- Descriptive: both KD arms (R2, P4t1) show higher bus recall at conf 0.25 than R1 (0.497 / 0.486 against 0.413) and
  about twice the truck FP (2,613 / 2,758 against 1,358). The calibration effect and the truck FP come with KD in
  general, not with the COCO teacher in particular.

**Consequences.**
- Baseline comparisons at the default lr0 (A0c, A1c, FedProx, A5c) overstate Ours' lead. Any comparison table must
  show R3 next to A0c, and claims about Ours over FedAvg use R3 as the FedAvg reference.
- R3 and R2 have no ideal-scenario pair, so their missing-class gaps are unknown.

## Addendum A10 2026-11-28: low-lr baselines (before s42a-d run)

R3 showed the default lr0 0.01 baseline is weak. The reference baselines are rerun at the same lr0 × 0.1:

| Session | Arm | Scenario | Seed | Purpose |
|---|---|---|---|---|
| s42a | `A0clr01` | `s5motopooled` | 42 | missing-class gap of FedAvg at low lr |
| s42b | `A1clr01` (class-count FedAvg, lr0 × 0.1) | `s5moto` | 42 | class-count control at low lr |
| s42c | `FedProxclr01` (FedProx μ 0.01, lr0 × 0.1) | `s5moto` | 42 | FedProx at low lr |
| s42d | `A0clr01` | `s5moto` | 123 | second seed for the Ours − R3 lead |

- The factor 0.1 is not tuned further; no other lr is tried for any arm, Ours included.
- Reading: single-seed rule 0.03 (A6). With s42d, Ours − A0clr01 on `s5moto` has 2 seeds per arm; the zone rules
  of A2/A4 apply with the Welch threshold.
- The low-lr FedAvg (A0clr01) replaces A0c as the FedAvg reference in comparison tables; A0c stays reported.

## Result A10 part 1 (s42a, s42d, 2026-11-28)

`A0clr01` (FedAvg, lr0 0.001), YOLO11m 960. s42a 5.34 h, s42d 5.62 h. AP50 mean of rounds 10/20.

| Arm | Seed | Scenario | mAP50 | bus | truck | motorcycle | bus recall / precision r20 |
|---|---|---|---|---|---|---|---|
| A0clr01 | 42 | missing | 0.604 | 0.569 | 0.579 | 0.475 | 0.389 / 0.778 |
| A0clr01 | 123 | missing | 0.602 | 0.559 | 0.579 | 0.477 | 0.372 / 0.771 |
| A0clr01 | 42 | ideal | 0.600 | 0.570 | 0.572 | 0.461 | 0.516 / 0.620 |
| P4t1 | 42 / 123 | missing | 0.642 / 0.643 | 0.602 / 0.601 | 0.622 / 0.622 | 0.523 / 0.526 | 0.486 / 0.470 |

**Ours − A0clr01 on `s5moto`, 2 seeds per arm (A2/A4, Welch df).**

| Metric | per-seed difference (42 / 123) | d | t95 | Zone |
|---|---|---|---|---|
| mAP50 | +0.038 / +0.041 | +0.040 | 0.007 | Ours higher |
| bus | +0.033 / +0.042 | +0.037 | 0.061 | not supported (df about 1) |
| truck | +0.043 / +0.043 | +0.043 | < 0.01 | Ours higher |
| motorcycle | +0.048 / +0.049 | +0.048 | 0.009 | Ours higher |

- With two seeds per arm the Welch df is about 1 for bus (t = 12.7), so bus does not clear the threshold even though
  both per-seed differences exceed 0.03. Reported as not supported.

**Missing-class gap of FedAvg at low lr (seed 42, single-seed rule).**
- Bus AP50 gap, ideal − missing: A0clr01 +0.001, A0c +0.027, P4noKDt1 +0.019, P4t1 +0.036.
- At lr0 0.001 the FedAvg bus AP50 gap is gone; truck and motorcycle are higher in the missing scenario.
- Bus recall at conf 0.25 still drops (0.516 → 0.389): the operating-point effect remains, the ranking effect does not.
- P4t1 − A0clr01 gap: +0.035, above 0.03. Descriptively Ours has a larger missing-class bus gap than low-lr FedAvg.

**Consequences.**
- H1 at the AP level depends on the learning rate: with lr0 0.001, missing bus on 3 of 5 clients costs no bus AP50
  (one seed; s42a seed 123 would confirm).
- What remains of the missing-class effect is score compression at a fixed threshold.
- Ours' lead over a tuned FedAvg is about +0.04 mAP50 and is general (car, truck, motorcycle too), not missing-class
  specific.

## Addendum A11 2026-11-28: three seeds for Ours and the low-lr FedAvg reference (before s43a-c, s38e/f run)

| Session | Arm | Scenario | Seed |
|---|---|---|---|
| s43a | `A0clr01` | `s5motopooled` | 123 |
| s43b | `A0clr01` | `s5moto` | 2024 |
| s43c | `A0clr01` | `s5motopooled` | 2024 |
| s38e | `P4t1` | `s5moto` | 2024 (re-push on phdatt) |
| s38f | `P4t1` | `s5motopooled` | 2024 (re-push on phdatt) |

- With these, `A0clr01` and `P4t1` have 3 seeds in both scenarios. The A2/A4 zones (Welch df) are read for the bus
  gap (`P4t1` against `A0clr01`) and for the missing-scenario lead (mAP50 and per class).
- No arm, seed or scenario is added or dropped after the results are seen. Technical failures are re-pushed once and
  logged.
- P4t1 takes about 10 h per run (not 5.5 h as first noted for s38e/f).

## Result A10 part 2 and A11 interim (s42b, s42c, s43a, s38e, 2026-11-29)

YOLO11m 960, AP50 mean of rounds 10/20. s42b 5.50 h, s42c 5.48 h, s43a 5.04 h, s38e 9.32 h.

| Arm | Seed | Scenario | mAP50 | car | bus | truck | motorcycle | bus recall / precision r20 |
|---|---|---|---|---|---|---|---|---|
| A1clr01 | 42 | missing | 0.601 | 0.793 | 0.560 | 0.578 | 0.474 | 0.366 / 0.804 |
| FedProxclr01 | 42 | missing | 0.600 | 0.793 | 0.565 | 0.579 | 0.465 | 0.379 / 0.780 |
| A0clr01 | 123 | ideal | 0.597 | 0.797 | 0.562 | 0.568 | 0.461 | 0.520 / 0.616 |
| P4t1 | 2024 | missing | 0.643 | 0.822 | 0.599 | 0.623 | 0.530 | 0.487 / 0.767 |

**Low-lr reference baselines (seed 42, `s5moto`, single-seed rule 0.03).**
- A0clr01 / A1clr01 / FedProxclr01: mAP50 0.604 / 0.601 / 0.600, bus 0.569 / 0.560 / 0.565. All differences below
  0.01: at lr0 0.001 neither class-count weighting nor FedProx changes the result (as at lr0 0.01, s38a/b).
- Ours − each: mAP50 +0.038 / +0.041 / +0.042, bus +0.033 / +0.042 / +0.037, all above 0.03.

**Bus gap of FedAvg at low lr, 2 seeds.** Ideal − missing bus AP50: seed 42 +0.001, seed 123 +0.003. The seed-123 run
confirms the A10 part 1 reading: no missing-class bus AP50 loss at lr0 0.001. Bus recall at conf 0.25 drops again
(0.520 → 0.372): score compression repeats.

**Ours − A0clr01 on `s5moto`, P4t1 3 seeds (42/123/2024), A0clr01 2 seeds (42/123); interim, s43b pending.**

| Metric | d | t95 | Zone |
|---|---|---|---|
| mAP50 | +0.040 | 0.009 | Ours higher |
| car | +0.029 | 0.009 | Ours higher |
| bus | +0.037 | 0.056 | not supported (df about 1) |
| truck | +0.043 | 0.001 | Ours higher |
| motorcycle | +0.050 | 0.008 | Ours higher |

- P4t1 seed 2024 repeats seeds 42/123 within 0.002 on every class (mAP50 0.642 / 0.643 / 0.643).
- Bus gap P4t1 vs A0clr01, 2 seeds each (42/123): +0.039 vs +0.002. Read in the A11 zone once s38f and s43c give the
  third seed.

## Result A11 (s43b, s43c, s38f, 2026-11-30): three seeds for Ours and the low-lr FedAvg reference

YOLO11m 960, AP50 mean of rounds 10/20. s43b 5.94 h, s43c 5.77 h, s38f 10.99 h (rounds 10 and 20 evaluated, arm
completed inside the 11 h timeout).

| Arm | Seed | Scenario | mAP50 | car | bus | truck | motorcycle | bus recall / precision r20 |
|---|---|---|---|---|---|---|---|---|
| A0clr01 | 2024 | missing | 0.603 | 0.792 | 0.567 | 0.580 | 0.471 | 0.404 / 0.772 |
| A0clr01 | 2024 | ideal | 0.596 | 0.797 | 0.573 | 0.563 | 0.449 | 0.535 / 0.609 |
| P4t1 | 2024 | ideal | 0.661 | 0.823 | 0.644 | 0.641 | 0.535 | 0.579 / 0.703 |

**Ours − A0clr01, 3 seeds per arm (42/123/2024), mean ± sd, Welch t95 (A2/A4 zones).**

| Scenario | Metric | Ours | A0clr01 | d | t95 | Zone |
|---|---|---|---|---|---|---|
| missing | mAP50 | 0.643 ± 0.001 | 0.603 ± 0.001 | +0.040 | 0.002 | Ours higher |
| missing | car | 0.821 ± 0.001 | 0.792 ± 0.001 | +0.029 | 0.002 | Ours higher |
| missing | bus | 0.601 ± 0.002 | 0.565 ± 0.005 | +0.036 | 0.012 | Ours higher |
| missing | truck | 0.622 ± 0.001 | 0.579 ± 0.001 | +0.043 | 0.001 | Ours higher |
| missing | motorcycle | 0.526 ± 0.004 | 0.474 ± 0.003 | +0.052 | 0.008 | Ours higher |
| ideal | mAP50 | 0.658 ± 0.003 | 0.598 ± 0.002 | +0.060 | 0.006 | Ours higher |
| ideal | bus | 0.641 ± 0.003 | 0.568 ± 0.006 | +0.073 | 0.012 | Ours higher |

**Missing-class gap, ideal − missing AP50, 3 seeds (42/123/2024).**

| Arm | bus | truck | motorcycle | mAP50 |
|---|---|---|---|---|
| A0clr01 | +0.001 / +0.003 / +0.006 (mean +0.003) | −0.012 | −0.017 | −0.005 |
| P4t1 | +0.036 / +0.041 / +0.045 (mean +0.041) | +0.013 | +0.005 | +0.015 |
| A0c (lr0 0.01) | +0.027 / +0.010 / +0.015 (mean +0.017) | +0.019 | +0.022 | +0.016 |

- Gap P4t1 − gap A0clr01, bus: d +0.037, t95 0.009 (df 3.1): Ours' bus gap is larger than low-lr FedAvg's.
- Bus recall at conf 0.25, A0clr01 ideal / missing: 0.516 / 0.389, 0.520 / 0.372, 0.535 / 0.404 (3 of 3 seeds).

**Reading (pre-registered in A11).**
- The bus lead of Ours over A0clr01 in the missing scenario is now supported (3 seeds; with 2 seeds it was not).
  The lead covers every class and is larger in the ideal scenario, so it is a general recipe gain, not a
  missing-class-specific one.
- Low-lr FedAvg loses no bus AP50 when bus is absent on 3 of 5 clients (+0.003 ± 0.003). H1 at the AP level is not
  supported once lr is tuned; what remains is score compression at a fixed threshold (bus recall −0.13 at conf 0.25).
- Ours does not shrink the missing-class gap; its gap is larger (+0.041 vs +0.003), because Ours gains more where
  bus is present on all clients. Criterion §22.1 holds against FedAvg; the mechanism claim (missing-class
  protection) is not supported.

## Observation after A11 (2026-12-01, descriptive, not pre-registered): round 10 vs round 20

Per-seed AP50, YOLO11m 960, from `artifacts/results/summary/round_metrics_all.csv`.

| Arm | Scenario | mAP50 r10 → r20 (seeds 42/123/2024) | bus r10 → r20 |
|---|---|---|---|
| A0clr01 (constant lr0 0.001) | missing | 0.615→0.593, 0.612→0.591, 0.612→0.594 | 0.577→0.562, 0.573→0.544, 0.572→0.563 |
| A0clr01 | ideal | 0.612→0.587, 0.610→0.584, 0.609→0.582 | 0.588→0.552, 0.584→0.540, 0.588→0.557 |
| P4t1 (cosine 0.01 → 0.0005) | missing | 0.629→0.656, 0.628→0.657, 0.630→0.657 | 0.582→0.622, 0.585→0.618, 0.576→0.621 |
| P4t1 | ideal | 0.642→0.669, 0.646→0.666, 0.652→0.669 | 0.623→0.652, 0.630→0.654, 0.633→0.655 |

- Every constant-lr arm at lr0 0.001 (A0clr01, A1clr01, FedProxclr01) peaks at round 10 and loses about 0.02 mAP50
  by round 20; every cosine arm (P4t1, P4noKDt1, A5cLRt1) gains about 0.03 between rounds 10 and 20.
- At round 10 alone, Ours − A0clr01 (missing) is about +0.016 mAP50 and +0.007 bus; most of the r10/r20 lead comes
  from round 20, where the cosine schedule has annealed and the constant-lr arm has declined.
- The pre-registered reading (mean of rounds 10/20) stands. The observation means the lead cannot yet be attributed
  to KD or RFS: the arm that isolates the schedule (FedAvg + cosine lr, no RFS, no KD) has not been run.

## Addendum A12 2026-12-01: FedAvg with the cosine schedule only (before s44a/b run)

The round 10 vs 20 observation leaves the schedule as a confound between `P4t1` and `A0clr01`. A12 adds the arm
that isolates it.

| Session | Arm | Scenario | Seed |
|---|---|---|---|
| s44a | `A0cLR` (`A0c` + cosine round lr 0.01 → 0.0005, no KD, no RFS) | `s5moto` | 42 |
| s44b | `A0cLR` | `s5motopooled` | 42 |

`A0cLR` = `A0c` + `lr_cosine` = `P4noKDt1` without RFS (tested in `tests/test_experiment_arms.py`).

Reading rule, fixed before the runs (single seed, A6: differences above 0.03 only; mean of rounds 10/20; rounds 10
and 20 also reported separately):
- **Schedule effect:** `A0cLR` − `A0clr01` (seed 42) per class and mAP50, both scenarios.
- **What the schedule leaves to KD + RFS:** `P4t1` − `A0cLR` (seed 42). If every difference is below 0.03, the
  `P4t1` lead over `A0clr01` is attributed to the schedule; if above, to KD + RFS (split by `P4noKDt1` − `A0cLR`
  = RFS on the schedule, and `P4t1` − `P4noKDt1` = KD, both already run).
- **Missing-class gap:** bus gap of `A0cLR` (ideal − missing) against `A0clr01` (+0.001, seed 42) and `P4t1`
  (+0.036, seed 42), descriptive.
- Further seeds (123, 2024) only if a reading above lands within 0.01 of the 0.03 threshold; decided before
  looking at per-class tables beyond that check. No other arm or lr value is added on these results.

## Result A12 (s44a, s44b, 2026-12-01)

`A0cLR` (FedAvg + cosine round lr 0.01 → 0.0005, no KD, no RFS), YOLO11m 960, seed 42. s44a 5.20 h, s44b 5.53 h.
AP50 mean of rounds 10/20 (round 10 → 20 in brackets).

| Arm (seed 42) | Scenario | mAP50 | car | bus | truck | moto |
|---|---|---|---|---|---|---|
| A0clr01 | missing | 0.604 (0.615 → 0.593) | 0.793 | 0.569 | 0.579 | 0.475 |
| **A0cLR** | missing | **0.569 (0.570 → 0.568)** | 0.791 | 0.542 | 0.554 | 0.390 |
| P4noKDt1 | missing | 0.639 (0.621 → 0.656) | 0.821 | 0.611 | 0.639 | 0.483 |
| P4t1 | missing | 0.642 (0.629 → 0.656) | 0.821 | 0.602 | 0.622 | 0.523 |
| A0clr01 | ideal | 0.600 | 0.797 | 0.570 | 0.572 | 0.461 |
| **A0cLR** | ideal | **0.567** | 0.793 | 0.541 | 0.559 | 0.376 |
| P4t1 | ideal | 0.656 | 0.822 | 0.638 | 0.633 | 0.530 |

Bus recall / precision at conf 0.25, round 20: missing 0.435 / 0.725, ideal 0.476 / 0.632.

**Reading (rule fixed in A12, single seed, differences above 0.03).**
- **Schedule effect, `A0cLR` − `A0clr01`:** missing mAP50 −0.035, moto −0.085 (both beyond 0.03, `A0cLR` lower);
  bus −0.027, truck −0.025, car −0.002 (below). Ideal: mAP50 −0.033, moto −0.085. The cosine schedule from 0.01
  is worse than a constant 0.001, and `A0cLR` is flat between rounds 10 and 20 (0.570 → 0.568).
- **`P4t1` − `A0cLR`:** missing mAP50 +0.073, bus +0.060, truck +0.068, moto +0.133, car +0.030 (at the
  threshold, not above). The `P4t1` lead over `A0clr01` is **not** attributed to the schedule.
- **Split on the schedule:** RFS (`P4noKDt1` − `A0cLR`) missing mAP50 +0.070, bus +0.069, truck +0.085, moto +0.093;
  KD (`P4t1` − `P4noKDt1`) +0.003, bus −0.009, moto +0.040. Within the recipe, RFS carries the gain; KD adds
  motorcycle.
- **Missing-class bus gap (descriptive):** `A0cLR` −0.001, `A0clr01` +0.001, `P4noKDt1` +0.019, `P4t1` +0.036.
  The schedule does not open the gap; adding RFS and then KD widens it (each step below 0.03).
- The round 10 → 20 rise of the cosine arms (observation after A11) needs RFS: `A0cLR` alone does not rise.

**Caveat, not covered by the rule.** RFS raises each client's epoch from 3,000 to about 4,300–4,600 image
draws, so `P4noKDt1` − `A0cLR` mixes resampling of rare-class images with about 1.5× more local steps. The rule
attributes the difference to RFS as implemented; separating the two needs an equal-steps control (own addendum).

**Further seeds.** Per A12, readings within 0.01 of the threshold trigger seeds 123 and 2024: `A0cLR` − `A0clr01`
mAP50 (−0.035), bus (−0.027), truck (−0.025), and `P4t1` − `A0cLR` car (+0.030). Four runs (2 seeds × 2
scenarios, about 22 GPU h) pending approval.

## Addendum A13 (2026-12-07): further A12 seeds, equal-steps RFS control, untouched test set

Fixed before any of these runs starts. Approved by the user on 2026-12-07 for this week's quota.

| Session | Owner | Run | Scenario | Seed |
|---|---|---|---|---|
| s45a / s45b | goshihayashi | `A0cLR` | `s5moto` / `s5motopooled` | 123 |
| s45e / s45f | goshihayashi | `A0cLR` | `s5moto` / `s5motopooled` | 2024 |
| s45c / s45d | phdatt | `A0cLRu1` (new) | `s5moto` / `s5motopooled` | 42 |
| s45g | phdatt | evaluation only (no training) | holdout + val | - |

**1. A12 further seeds.** With seeds 42/123/2024, `A0cLR` − `A0clr01` and `P4t1` − `A0cLR` are read with the
3-seed rule (Welch 95 % CI of the difference, mean of rounds 10/20, mAP50 and per class, both scenarios). A
reading is supported when the CI excludes 0. All four A12 near-threshold readings are reported whatever the
outcome; no other arm is added on these results.

**2. Equal-steps control `A0cLRu1`.** `A0cLRu1` = `P4noKDt1` with every image of a client at the client's mean
repeat factor (`src/preservation/rfs.py`, `uniform=True`): the same expected draws per round as RFS t = 1.0, no
class preference. Single seed (42), A6 rule (differences above 0.03), mean of rounds 10/20.
- Steps effect: `A0cLRu1` − `A0cLR`. Class-resampling effect: `P4noKDt1` − `A0cLRu1`.
- If `P4noKDt1` − `A0cLRu1` is at most 0.03 on mAP50 and on bus (missing scenario), the RFS gain of Result A12
  is attributed to the extra local steps; above 0.03 on either, to the resampling of rare-class images.
  Truck and motorcycle are reported, not decisive.
- Check before reading: the draws per client and round of `A0cLRu1` are within 2 % of `P4noKDt1`
  (`clients/*/rfs_round_*` lists). If not, the run is reported as `failed-valid` for this question.
- Bus gap (ideal − missing) of `A0cLRu1`, descriptive.

**3. Untouched test set (H).** Every configuration was chosen on the full val split, so a split of val cannot
remove that selection. `configs/holdout/bdd_train_holdout_v1.txt` (`scripts/make_holdout.py`, seed 2026,
list sha12 `e370f89f30b3`): 8,000 train images that hold a target class and lie outside every YOLO11-era
partition manifest (`s0_iid_seed42`, used only by YOLOv8n G3/G4 runs, is not excluded; it deals out the whole
split). Boxes from the release labels: car 83,191, bus 1,230, truck 3,486, motorcycle 0 (every train motorcycle
image is in the allmoto partitions, ADR-023). Kaggle reads `det_20` labels; the notebook stores the list of
images actually linked.
- Evaluated: `A0c`, `A0clr01`, `P4t1`, 3 seeds × missing / ideal, rounds 10 and 20, the val protocol
  (`eval_size_split.py`, conf 0.001, multi-label NMS, 960 px), per-detection dumps kept.
- Metrics: AP50 car / bus / truck and their mean (mAP50-3), mean of rounds 10/20. Motorcycle is absent.
- Primary readings (3 seeds, Welch 95 % CI): (a) `P4t1` − `A0clr01`, missing scenario, mAP50-3 and bus;
  (b) the bus specificity of `P4t1` and `A0clr01` against car (truck is itself missing on C3, motorcycle absent).
- A val claim **holds** when the holdout difference has the same sign and its CI excludes 0, is **weakened** when
  the sign agrees but the CI includes 0, and is **not reproduced** when the sign reverses. The val − holdout
  difference of each reading is reported as the size of the selection effect, with the caveat that the holdout
  is drawn from train, not from val.
- The holdout is evaluated once. No configuration, threshold or round is chosen on it.

**4. `A0clr01` diagnostics on val.** Round-20 PR dumps and D1 (multi-label, conf 0.25) for `A0clr01`, 3 seeds ×
2 scenarios, so the mechanism table (recall at precision ≥ 0.7, oracle F1 and threshold, lost bus TP) is
repeated on the tuned FedAvg. Descriptive, as for `A0c`; no decision rule.

**Budget.** `A0cLR` about 5.4 h per run (4 runs, about 22 h, goshihayashi). `A0cLRu1` about 7.5–8 h per run
(same draws as `P4noKDt1`, 7.3 / 8.2 h; 2 runs, about 16 h, phdatt). s45g about 5 h on two T4 (36 holdout
evaluations of 8,000 images, 6 val dumps, 6 D1). Checkpoints: private dataset `phdatt/flops-ckpt-holdout`
(18 runs, rounds 10 and 20, 2.8 GB).

## Result A13 part 1 (s45g, s45a; 2026-12-07)

**3. Untouched test set (s45g, 4.5 h on two T4).** All 8,000 holdout images linked on Kaggle (`det_20` labels;
car 83,191, bus 1,230, truck 3,486, motorcycle 0 boxes). AP50 mean of rounds 10/20, 3 seeds, Welch 95 % CI.

| Reading | val | holdout | Rule A13.3 |
|---|---|---|---|
| `P4t1` − `A0clr01`, missing, mAP50-3 | +0.036 [+0.031, +0.041] | +0.042 [+0.039, +0.045] | holds |
| `P4t1` − `A0clr01`, missing, bus | +0.035 [+0.023, +0.048] | +0.037 [+0.029, +0.045] | holds |
| `P4t1` − `A0clr01`, missing, car / truck | +0.029 / +0.043 | +0.030 / +0.060 | holds |
| `P4t1` − `A0clr01`, ideal, mAP50-3 / bus | +0.055 / +0.073 | +0.051 / +0.058 | holds |
| `P4t1` bus specificity vs car | +0.039 [+0.033, +0.046] | +0.039 [+0.033, +0.046] | holds |
| `A0clr01` bus specificity vs car | −0.001 [−0.013, +0.011] | +0.015 [+0.005, +0.024] | val null not reproduced |
| `A0c` bus specificity vs car (reference) | +0.012 [−0.009, +0.033] | +0.016 [+0.011, +0.021] | sign agrees, CI now above 0 |

Holdout AP50 is 0.00–0.03 below val for every arm (car 0.012 lower throughout), so the holdout is slightly harder
but ranks the arms the same way. Selection effect: the `P4t1` lead over `A0clr01` is not smaller on the holdout
(mAP50-3 +0.042 vs +0.036); no sign that choosing the recipe on val inflated it. The `P4t1` − `A0c` readings also
hold on every class and scenario (missing mAP50-3 +0.089, bus +0.113).

Reading of (b): on the holdout, FedAvg at both lr shows a small bus-specific drop against car (+0.015 / +0.016,
CI above 0), about 40 % of `P4t1`'s +0.039. On val the same comparison against car was +0.012 (`A0c`) and
−0.001 (`A0clr01`) with CIs across 0. The val statement "FedAvg AP50 specificity is inconclusive" therefore
stands for val only; on unseen data a small specific drop appears for FedAvg. Caveats: car is the only control
(motorcycle absent, truck itself missing on C3); the CIs measure training noise across seeds, not image sampling;
1,230 bus boxes.

**4. `A0clr01` diagnostics on val (round 20, 3 seeds; range over seeds).** D1 failed technically (the runner's
link root holds directory symlinks that `analyze_errors.find_runs` does not walk; "no run with checkpoint");
the dumps completed.

| Bus, val, round 20 | `A0c` ideal → missing | `A0clr01` ideal → missing |
|---|---|---|
| Recall at precision ≥ 0.7 | 0.41–0.42 → 0.37–0.39 | 0.47–0.48 → 0.44–0.46 |
| Oracle best F1 | 0.52–0.54 → 0.51–0.52 | 0.56–0.57 → 0.54–0.56 |
| Oracle threshold | 0.38–0.50 → 0.02–0.06 | 0.44–0.53 → 0.13–0.20 |
| Recall at conf 0.25 | 0.51–0.53 → 0.20–0.24 | 0.54–0.57 → 0.40–0.44 |
| Bus TP lost at conf 0.25 | 442–527 | 198–229 |

Score compression is still present at lr 0.001 but about half as large: the oracle threshold falls by about 0.33
instead of 0.40, and the TP lost at 0.25 halves. The confusion split (share going to car) needs the D1 rerun.

**1. A12 further seeds, interim.** s45a (`A0cLR`, missing, seed 123, 5.27 h): mAP50 0.576, car 0.791, bus 0.554,
truck 0.554, motorcycle 0.407 (seed 42: 0.569 / 0.542 / 0.554 / 0.390). s45b (`A0cLR`, ideal, seed 123): mAP50
0.571, car 0.794, bus 0.548, truck 0.557, motorcycle 0.385. Seed 123 repeats seed 42 on every reading (per seed
42 / 123): `A0cLR` − `A0clr01` mAP50 −0.035 / −0.025 (missing), −0.032 / −0.026 (ideal), motorcycle −0.086 / −0.070
and −0.085 / −0.076, bus −0.027 / −0.005 and −0.029 / −0.014; `P4t1` − `A0cLR` mAP50 +0.073 / +0.066 (missing),
+0.089 / +0.085 (ideal), bus +0.060 / +0.047 and +0.096 / +0.094. `A0cLR` bus gap ideal − missing −0.001 / −0.006.
Read with the 3-seed rule once s45e, s45f complete.

## Result A13 part 2 (s45c; 2026-12-07)

**2. Equal-steps control, missing scenario (s45c, `A0cLRu1`, seed 42, 7.4 h).** Check passed: over the 100
client-rounds the draws of `A0cLRu1` are within −1.6 % / +1.3 % of `P4noKDt1` (total 439,379 vs 439,104, about
4,400 per client and round from 3,000 images); at most 2 copies of an image instead of 3. AP50 mean of rounds 10/20.

| Missing, seed 42 | mAP50 | car | bus | truck | motorcycle |
|---|---|---|---|---|---|
| `A0cLR` | 0.569 | 0.791 | 0.542 | 0.554 | 0.390 |
| `A0cLRu1` | 0.627 | 0.821 | 0.591 | 0.622 | 0.473 |
| `P4noKDt1` | 0.639 | 0.821 | 0.612 | 0.639 | 0.483 |
| `P4t1` | 0.642 | 0.821 | 0.602 | 0.622 | 0.523 |
| Steps effect `A0cLRu1` − `A0cLR` | +0.058 | +0.030 | +0.049 | +0.068 | +0.083 |
| Resampling effect `P4noKDt1` − `A0cLRu1` | +0.012 | +0.000 | +0.020 | +0.017 | +0.010 |

Rule A13.2: `P4noKDt1` − `A0cLRu1` is +0.012 on mAP50 and +0.020 on bus, both at most 0.03. The RFS gain of
Result A12 is attributed to the extra local steps (about 84 % of `P4noKDt1` − `A0cLR` on mAP50, 71 % on bus),
not to the preference for rare-class images. Single seed; the resampling effect is positive on every class but
below the A6 threshold.

Consequence for the comparison with tuned FedAvg: `P4t1` trains about 1.45× the images per round of `A0clr01`.
At equal draws, `P4t1` − `A0cLRu1` is +0.015 mAP50, bus +0.011, motorcycle +0.050 (single seed), against
+0.038 / +0.033 for `P4t1` − `A0clr01` on val. Most of the recipe's lead over tuned FedAvg is therefore a compute
difference; the part that survives equal steps is mainly motorcycle (KD, Result A12). `A0clr01` at 1.45× steps
was not run. The ideal-scenario half (s45d) is pending.

**2. Equal-steps control, ideal scenario (s45d, `A0cLRu1`, seed 42, 7.5 h).** Draws check passed (−0.9 % /
+1.5 % per client-round; total 482,679 vs 482,575).

| Ideal, seed 42 | mAP50 | car | bus | truck | motorcycle |
|---|---|---|---|---|---|
| `A0cLR` | 0.567 | 0.793 | 0.541 | 0.560 | 0.376 |
| `A0cLRu1` | 0.638 | 0.823 | 0.622 | 0.639 | 0.468 |
| `P4noKDt1` | 0.641 | 0.824 | 0.630 | 0.640 | 0.469 |
| `P4t1` | 0.656 | 0.822 | 0.638 | 0.633 | 0.530 |
| Steps effect `A0cLRu1` − `A0cLR` | +0.071 | +0.030 | +0.081 | +0.080 | +0.092 |
| Resampling effect `P4noKDt1` − `A0cLRu1` | +0.003 | +0.001 | +0.008 | +0.001 | +0.001 |

With bus on every client, class resampling adds nothing beyond the extra steps. At equal draws `P4t1` −
`A0cLRu1` is +0.018 mAP50, bus +0.016, motorcycle +0.062 (missing: +0.015 / +0.011 / +0.050).

Bus gap ideal − missing (descriptive, seed 42; car gap +0.001 to +0.004 for every arm):

| Arm | bus gap | bus − car specificity |
|---|---|---|
| `A0clr01` | +0.001 | −0.003 |
| `A0cLR` | −0.001 | −0.004 |
| `A0cLRu1` | +0.031 | +0.028 |
| `P4noKDt1` | +0.019 | +0.016 |
| `P4t1` | +0.036 | +0.034 |

Reading: the wider bus gap of the recipe (Result A13 part 1) appears with the extra local steps; FedAvg at the
same steps shows it (+0.031) while FedAvg at fewer steps does not. Class resampling narrows it by 0.012
(resampling effect on bus +0.020 missing vs +0.008 ideal), KD widens it again. Single seed, below the A6
threshold; not a claim. A13.2 closes with the attribution of Result A13 part 2: the RFS gain is a steps effect.

## Result A13 part 3 (s45e; s45f cancelled; 2026-12-08)

s45e (`A0cLR`, missing, seed 2024, 5.47 h): mAP50 0.568, car 0.792, bus 0.540, truck 0.549, motorcycle 0.389.
s45f (ideal, seed 2024) was cancelled on Kaggle while still queued and never started; the ideal readings use
`A0cLR` seeds 42/123 (Welch with n = 2 against 3).

**1. A12 further seeds (3-seed rule; ideal n = 2 for `A0cLR`).** AP50 mean of rounds 10/20, Welch 95 % CI.

| Reading | missing (3 v 3) | ideal (2 v 3 / 3 v 2) |
|---|---|---|
| `A0cLR` − `A0clr01`, mAP50 | −0.032 [−0.043, −0.021] | −0.028 [−0.037, −0.019] |
| `A0cLR` − `A0clr01`, bus | −0.020 [−0.036, −0.004] | −0.024 [−0.040, −0.008] |
| `A0cLR` − `A0clr01`, truck | −0.027 [−0.033, −0.021] | −0.009 [−0.019, +0.000] |
| `A0cLR` − `A0clr01`, motorcycle | −0.079 [−0.101, −0.057] | −0.077 [−0.100, −0.053] |
| `P4t1` − `A0cLR`, car | +0.030 [+0.029, +0.031] | +0.029 [+0.026, +0.032] |
| `P4t1` − `A0cLR`, mAP50 | +0.072 [+0.060, +0.083] | +0.088 [+0.080, +0.097] |
| `P4t1` − `A0cLR`, bus | +0.055 [+0.037, +0.073] | +0.097 [+0.076, +0.117] |

All four near-threshold readings of A12 are supported (CI excludes 0) except ideal truck, whose CI reaches 0.
The cosine schedule from 0.01 alone is worse than a constant 0.001 on every class but car, and the recipe's lead
over `A0cLR` is not a seed artifact. With Result A13 part 2 the decomposition of `P4t1` − `A0clr01` (missing,
seed 42, +0.038 mAP50) reads: schedule −0.035, extra local steps at the same draws as RFS +0.058, class
resampling +0.012, KD +0.003 (motorcycle +0.040). A13 is complete.
