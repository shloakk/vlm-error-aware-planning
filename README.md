# Error-Aware Meta-Action Conditioning for Autonomous Planning

CMPE 249, Fall 2026 - San José State University

**Team:** Parth Panchal, Nikhil Koganti, and Shloak Aggarwal

**Program:** M.S. Artificial Intelligence

**Paper:** [`docs/final_report/main.pdf`](docs/final_report/main.pdf)<br>
**Video:** [Error-Aware VLM Planning - Project Film](https://youtu.be/3qT4aYM4654)<br>
**Repository:** [shloakk/vlm-error-aware-planning](https://github.com/shloakk/vlm-error-aware-planning)

## Research question

Senna combines a vision-language model (VLM) that predicts a discrete driving
decision with a downstream trajectory planner. The published system trains the
planner with ground-truth decisions but supplies VLM-predicted decisions at
inference, creating a train-deployment mismatch.

This project asks:

> At the same action-error rate, does training a downstream planner with the
> structured mistakes made by Senna-VLM improve robustness more than training
> it with uniformly random mistakes?

The full Senna-E2E planner is not publicly released. We therefore use the
released VAD-Tiny model as a controlled open-source planning testbed and add a
small residual action adapter. The objective is not to claim a new
state-of-the-art planner; it is to isolate how the *distribution* of upstream
VLM errors affects downstream planning.

## Main result

C3 (Senna-shaped corruption) did **not** significantly outperform C2
(matched-rate uniform corruption) over all 5,119 planning-valid validation
samples. The effect was error-dependent:

- C3 significantly improved mean open-loop L2 for the dominant speed-only
  error group: delta(C3-C2) = -0.00607 m, 95% scene-bootstrap CI
  [-0.01113, -0.00059].
- C3 significantly regressed for the rare compound speed-and-path error group:
  delta = +0.01700 m, 95% CI [0.00376, 0.03153].
- The aggregate difference was inconclusive: delta = -0.00022 m, 95% CI
  [-0.00234, 0.00186].

The evidence supports **targeted robustness**, not a universal advantage from
matching the empirical error distribution.

## Controlled conditions

| ID | Training-time planner input | Purpose |
|---|---|---|
| C0 | No meta-action adapter | Released VAD-Tiny baseline |
| C1 | Ground-truth speed and path | Clean-conditioning reference |
| C2 | Uniformly wrong action with probability 0.2935768 | Matched-rate control |
| C3 | Error sampled from the training-split Senna joint confusion table | Error-aware condition |

C1-C3 use the same adapter architecture, seed (249), optimizer, aligned
23,930-sample training annotation, and three-epoch budget. VAD-Tiny is frozen;
only the 296,224-parameter residual adapter is trained. All three trained models
are evaluated with the same complete 6,019-token Senna validation cache. VAD's
future-valid flag leaves 5,119 samples in planning-metric denominators.

## Verified aggregate results

Lower is better. `Obj.` is center-point collision rate; `Box` uses the VAD ego
footprint collision test.

| Condition | L2 1s | L2 2s | L2 3s | Obj. 3s | Box 3s |
|---|---:|---:|---:|---:|---:|
| C0 | 0.4627 | 0.7634 | 1.1214 | 0.000065 | 0.005730 |
| C1 | 0.4146 | **0.6652** | 0.9929 | 0.000130 | **0.005437** |
| C2 | 0.4175 | 0.6681 | **0.9820** | 0.000098 | 0.005502 |
| C3 | **0.4123** | 0.6675 | 0.9872 | 0.000098 | **0.005437** |

The tiny mixed-horizon ranking differences should not be read as a decisive
aggregate C3 win; the paired scene bootstrap above is the inferential result.

Machine-readable values and run provenance are in
[`artifacts/final_results`](artifacts/final_results).

## Method

Each action is represented by a speed class and a path class. Separate
32-dimensional embeddings are concatenated and passed through a two-layer MLP.
Its output is added as a residual to the tensor entering VAD's ego future
decoder. The last projection is initialized to zero, so adding the adapter does
not alter the released checkpoint before optimization.

The implementation is in:

- [`integrations/vad/conditioned_vad_head.py`](integrations/vad/conditioned_vad_head.py)
- [`integrations/vad/conditioned_vad.py`](integrations/vad/conditioned_vad.py)
- [`integrations/vad/prepare_config.py`](integrations/vad/prepare_config.py)

## Repository layout

```text
artifacts/final_results/  Verified metrics, uncertainty, and run manifest
configs/                  Paths, dependency constraints, upstream locks
docs/final_report/        LaTeX paper, bibliography, and vector figures
integrations/vad/         Residual action adapter and config generation
scripts/hpc/              SLURM validation, inference, training, evaluation
src/error_audit/          Parsing and Senna confusion analysis
src/senna_cache/          Manifest generation and resumable inference
tests/                    Dependency-light unit tests
```

Datasets, weights, environments, prediction caches, and credentials are
excluded from Git.

## Reproduce the experiment

### 1. Configure private paths

```bash
cp .env.example .env
# Replace every placeholder with an absolute path.
set -a
source .env
set +a
python3 -m src.config
python3 -m unittest discover -s tests -v
```

### 2. Stage pinned sources and validate environments

The exact upstream revisions are recorded in
[`configs/upstream-lock.json`](configs/upstream-lock.json). Follow
[`HPC_RUNBOOK.md`](HPC_RUNBOOK.md) for the Senna and legacy VAD environments.
Do not treat installation as validation: require the GPU probes to finish with
`SENNA_IMPORTS_OK` and `VAD_IMPORTS_OK`.

### 3. Build caches without split leakage

Run Senna on both splits. Fit the corruption rate and C3 confusion table only
from the **training** audit. The validation cache is used only as the common
deployment input for final evaluation.

```bash
SPLIT=train sbatch <cluster-options> scripts/hpc/senna_inference.sbatch
SPLIT=train sbatch <cluster-options> scripts/hpc/error_audit.sbatch
SPLIT=val   sbatch <cluster-options> scripts/hpc/senna_inference.sbatch
```

Build the ground-truth training cache and align the released VAD annotation to
its 23,930 tokens using the VAD Python environment (NumPy 1.19.5):

```bash
VAD_PY="$EXPERIMENT_ROOT/environments/vad/bin/python"

"$VAD_PY" scripts/align_vad_annotation.py \
  --annotation "$EXPERIMENT_ROOT/vad_data/vad_nuscenes_infos_temporal_train.pkl" \
  --cache "$EXPERIMENT_ROOT/caches/manifests/train_gt.jsonl" \
  --output "$EXPERIMENT_ROOT/vad_data/vad_nuscenes_infos_temporal_train_aligned.pkl"
```

### 4. Generate and train C1-C3

Generate every condition from the same training audit and aligned annotation:

```bash
TRAIN_AUDIT="$EXPERIMENT_ROOT/outputs/audit/train/metrics.json"
TRAIN_CACHE="$EXPERIMENT_ROOT/caches/manifests/train_gt.jsonl"
ALIGNED_TRAIN="$EXPERIMENT_ROOT/vad_data/vad_nuscenes_infos_temporal_train_aligned.pkl"

for CONDITION in c1 c2 c3; do
  python3 scripts/prepare_condition.py \
    --vad-root "$EXPERIMENT_ROOT/upstream/vad" \
    --condition "$CONDITION" \
    --cache "$TRAIN_CACHE" \
    --audit "$TRAIN_AUDIT" \
    --data-root "$EXPERIMENT_ROOT/vad_data" \
    --train-annotation "$ALIGNED_TRAIN" \
    --output "$EXPERIMENT_ROOT/caches/vad_configs/$CONDITION.py"
done
```

### 5. Train and evaluate

Generated configs use three epochs and text logging only. Submit one adapter
job per condition:

```bash
CONDITION=c1 VAD_CONFIG=<c1.py> VAD_CHECKPOINT=<released-vad-tiny.pth> \
  sbatch <cluster-options> scripts/hpc/vad_train_adapter.sbatch
# Repeat for c2 and c3.
```

Create a `real` config with the complete 6,019-token validation cache and
evaluate the C1-C3 epoch-3 checkpoints. Evaluate C0 with the released VAD-Tiny
checkpoint. Require `VAD_EVAL_OK`, scheduler exit `0:0`, and a nonempty
`planning_metrics.json` for every run. Full commands and artifact checks are in
[`HPC_RUNBOOK.md`](HPC_RUNBOOK.md).

## Tests

```bash
python3 -m unittest discover -s tests -v
bash -n scripts/environments/*.sh scripts/hpc/*.sh scripts/hpc/*.sbatch
git diff --check
```

## Limitations

- This is open-loop nuScenes evaluation, not closed-loop or real-vehicle safety
  validation.
- The study uses one deterministic seed and a three-epoch budget.
- VAD-Tiny is a controlled surrogate because the full Senna-E2E planner is not
  released.
- The main aggregate C3-C2 difference is statistically inconclusive.
- Compound action errors are rare (73 planning-valid samples), despite their
  measurable negative effect.

## References

- Jiang et al., [Senna](https://arxiv.org/abs/2410.22313), 2024.
- Song et al., [Senna-2](https://arxiv.org/abs/2603.11219), 2026.
- Jiang et al., [VAD](https://arxiv.org/abs/2303.12077), ICCV 2023.
- Caesar et al., [nuScenes](https://arxiv.org/abs/1903.11027), CVPR 2020.

## License and upstream code

This repository contains additive course-project code. Senna, VAD,
MMDetection3D, and nuScenes remain governed by their respective licenses and
terms. Dataset and checkpoint redistribution is intentionally excluded.
