# Five-output EfficientNet for ellipse localization and frame classification

This standalone experiment tests whether the existing two-stage preprocessing pipeline can be replaced by one EfficientNet with five outputs:

1. normalized center x (`cx`);
2. normalized center y (`cy`);
3. normalized radius x (`rx`);
4. normalized radius y (`ry`);
5. an informative-frame classification logit.

`sigmoid(output[4])` is a classification score, but it is not guaranteed to be a calibrated probability. The four geometric values are decoded with a sigmoid for the center and an exponential for the radii. Ellipses are axis-aligned because the existing annotations contain only `center_x`, `center_y`, `radius_x`, and `radius_y`; arbitrary rotation requires a fifth geometric output for angle.

The normal inference API is exactly `model(images) -> [batch, 5]`. The selected moment/ROI head still computes an internal dense mask at 64x64 and converts it to ellipse parameters with differentiable spatial moments. Thus it is a five-output model, but not a pure four-parameter regressor. The `single` head is the pure pooled-regression ablation.

## Why disjoint supervision matters

The available real annotation CSVs do not provide paired supervision for this experiment:

- `cropping/annotations_cropping_2025.csv`: 415 rows;
- `informative_frames/annotations_informative_2025.csv`: 2,905 rows, approximately 23% positive;
- exact filename intersection: zero rows.

The realistic synthetic benchmark therefore splits the training frames into 128 ellipse-only and 896 classification-only examples, preserving the approximate 1:7 annotation ratio. Joint training masks the unavailable task loss. The selected recipe goes further and optimizes the two stages separately, which avoids trying to balance gradients from incompatible annotation sets.

Real images were not available in the sandbox. All results below are synthetic and must not be presented as real-data parity. The real-data benchmark driver added below has been smoke-tested end to end on temporary images, but no real fold has been run in the sandbox.

## Selected architecture

The selected `moments_roi_early` model uses EfficientNet-B0 at 256x256:

1. Run early EfficientNet feature blocks through `spatial_level=3`.
2. Predict a 64x64 soft mask with a small convolutional head.
3. Convert mask moments to `(cx, cy, rx, ry)` and encode them as logit-center/log-radius values.
4. For classification only, apply a zero-initialized residual adapter to the early features. This adapter is not in the geometry path.
5. Align a square ROI around the predicted ellipse, with the same 5% margin as the existing crop pipeline, and suppress features outside a soft elliptical mask.
6. Run the remaining EfficientNet blocks on the 16x16 ROI, apply the ROI head and dropout, and produce one classification logit.

The early-ROI classification path explicitly uses float32 even when the surrounding training or validation pass uses AMP. This prevents float16 overflow in the ROI attention and remaining blocks from producing NaN logits; geometry training can still use AMP. Real evaluation also rejects non-finite outputs with a model-specific `RuntimeError` before metric calculation.

The two-stage reference remains UNet-B0 at 128x128, connected-component/ellipse fitting, and EfficientNet-B0 classification at 128x128 on the fitted crop. Both are evaluated at 256x256 for geometric metrics.

## Losses and task balancing

For encoded parameters `z`, the parameter loss is Smooth L1 with `beta=0.1`. Predicted and target ellipses are rendered by the same differentiable rasterizer. If `P` is the predicted soft mask and `T` the target soft mask, the fuzzy IoU is

```text
intersection = sum(min(P, T))
union        = sum(max(P, T))
soft_iou     = mean((intersection + 1e-4) / (union + 1e-4))
L_ellipse    = SmoothL1(z_prediction, z_target) + iou_weight * (1 - soft_iou)
L_cls        = BCEWithLogits(class_logit, label)
```

Using the same renderer for prediction and target is important: identical parameters produce exactly unit soft IoU. An earlier low-resolution sigmoid-rasterizer loss did not have this property and biased training.

For ordinary joint training, the fixed objective is

```text
L = ellipse_weight * L_ellipse + cls_weight * L_cls
```

with unavailable tasks masked to zero. Optional uncertainty weighting optimizes `precision * loss + 0.5 * log_variance` per task. In these disjoint-label experiments, uncertainty weighting and simple coefficient/task-sampling grids did not solve classification/localization interference.

The selected staged recipe avoids a joint coefficient altogether:

- **Geometry stage:** at most 40 epochs of `L_ellipse`; model selection uses validation ellipse IoU.
- **Classifier stage:** at most 30 epochs of `L_cls`; model selection uses validation PR-AUC with patience 8.
- Early backbone blocks through level 3 and the mask head are frozen, including BatchNorm statistics. The classification adapter, later EfficientNet blocks, and ROI classifier remain trainable.
- The later backbone uses learning rate `1e-4`; classification heads use `5e-4`.
- Geometry-only batches stop after level 3, so unused classifier blocks do not even update BatchNorm statistics.
- Geometry augmentation uses target-aware flips, scale, and translation. Classifier fine-tuning disables affine geometry augmentation and retains flips/gain/bias augmentation, matching the crop-classifier protocol more closely.

Because the classifier cannot change the early features used by the mask head, validation ellipse IoU remains constant throughout classifier fine-tuning. Regression tests check this invariance and the classifier-first variant's analogous PR-AUC invariance.

## Synthetic data

`synthetic.py` generates fundus-like ellipses, vessel-like structures, blur/contrast variation, and sharp distractors outside the fundus. Outside distractors are label-independent, preventing a full-frame classifier from solving the task using background sharpness alone.

The realistic `medium` setting samples focus from Beta(8, 3) for positives and Beta(3, 8) for negatives. The final protocol uses 1,024 training, 512 validation, and 512 test frames at 256x256, with a 23% positive rate. Data generation is deterministic for a given seed. Development used seed 42; confirmation uses fresh seeds with test data generated at `seed + 2`.

## Results

The working parity criterion for this investigation was an absolute direct-minus-baseline difference of at most 0.01 for both macro fitted-ellipse IoU and PR-AUC. It is an experiment criterion, not a user-specified or clinical threshold.

### Scaled development run

The 1,024-frame development run used seed 42 and 256 validation frames. Test evaluation was disabled.

| Direct IoU | Two-stage IoU | Delta | Direct PR-AUC | Two-stage PR-AUC | Delta |
|---:|---:|---:|---:|---:|---:|
| 0.982819 | 0.983299 | -0.000480 | 0.970676 | 0.973621 | -0.002945 |

### Fresh seed-300 confirmation

Both models were retrained with the final preset and 512 validation frames. The 512-frame test split was evaluated only after training and model selection.

| Split | Direct IoU | Two-stage IoU | Delta | Direct PR-AUC | Two-stage PR-AUC | Delta |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 0.983630 | 0.984538 | -0.000908 | 0.941714 | 0.943783 | -0.002068 |
| Untouched test | 0.984155 | 0.985109 | -0.000953 | 0.947651 | 0.947391 | +0.000260 |

On that test split, direct F1/accuracy were 0.898678/0.955078 versus 0.863436/0.939453 for the baseline. The direct model has 4,132,702 parameters versus 10,260,298. In the sequential five-thread CPU run, measured latency was 27.59 ms/frame versus 36.92 ms/frame. Latency varies between runs; `environment.json` and the raw results should accompany any comparison.

### Fresh seed-400 replication

The exact published preset was rerun with seed 400 and a new 512-frame test split.

| Split | Direct IoU | Two-stage IoU | Delta | Direct PR-AUC | Two-stage PR-AUC | Delta |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 0.983298 | 0.988233 | -0.004935 | 0.960783 | 0.955645 | +0.005138 |
| Untouched test | 0.983559 | 0.988436 | -0.004877 | 0.959350 | 0.963943 | -0.004593 |

Test F1 was 0.881057 versus 0.884120 and accuracy was 0.947266 for both. Measured CPU latency was 18.32 ms/frame versus 31.55 ms/frame. Across seeds 300 and 400, every primary untouched-test delta is within 0.005.

### Development observations

- On easier, fully paired synthetic data, a pure five-output B0 single head reached 0.981582 validation IoU versus 0.982831 for the two-stage model, with PR-AUC 1.0 for both.
- On disjoint data, joint moment training reached 0.976292 IoU but only 0.908465 PR-AUC, versus 0.978720 and 0.929306 for the tuned baseline. This motivated staged optimization rather than another loss-coefficient grid.
- The first 512-frame staged recipe passed seed 100 but failed seed 200 test PR-AUC (0.899759 versus 0.914706). It was not retained as final evidence. Doubling both disjoint training subsets closed the development gap and motivated the final 1,024/512/512 protocol with fresh confirmation seeds.

## Real one-fold A40 benchmark

`run_real.py` runs the experiment on the project's real fold CSVs and raw images. It answers the annotation-mismatch question directly: **the staged disjoint trainer is the solution, so pseudo-groundtruth is not required**. Geometry is learned from the cropping fold and classification from the separate informative-frame fold. Ellipse IoU and classification metrics are therefore reported on their respective validation sets, not falsely presented as paired per-image measurements.

Run the full default grid from the repository root:

```bash
python -u -m preproc_experiments.ellipse_cls.run_real \
  --out-dir preproc_experiments/results/ellipse_real \
  --fold 0 --train-device cuda --amp \
  --cpu-threads 16 --num-workers 8 --eval-workers 8 --batch-size 32
```

The default models are:

- `baseline`: the existing training/crop code with **UNet-B0 at 128×128**, largest-CC/ellipse fitting, and **EfficientNet-B0 at 128×128**;
- `moments_b0_128` and `moments_b0_256`: internal-mask moments with global classification;
- `moments_roi_b0_128` and `moments_roi_b0_256`: moments with final-feature ROI classification;
- `early_roi_b0_128` and `early_roi_b0_256`: the selected early-ROI/adapter architecture;
- `early_roi_b1_256` and `early_roi_b2_256`: larger backbones;
- `early_roi_b2_384`: larger backbone and input resolution.

`early_roi_b1_384` and `moments_roi_b0_128` are also implemented and can be selected explicitly. The 128×128 final-feature ROI model is valid, but its final EfficientNet map is only 4×4 before the 4×4 ROI alignment, whereas the 256×256 model has an 8×8 final map. Pooled/flattened heads and the loss-weight grids are not in the default run because the synthetic experiments already showed that they were poor uses of time. Use `--models baseline,early_roi_b0_128,early_roi_b2_384` to select a subset.

Pure five-value regression remains available as the `single` ablation, but it was not competitive in the synthetic experiments. Pooled direct regression at 128×128 reached approximately 0.9480 IoU versus 0.9972 for the baseline; flattened spatial heads reached only about 0.956, and stride-8 variants were unstable. Thus, directly regressing four ellipse coordinates and one logit from pooled features was empirically a poor option, not a mathematical impossibility. The selected external five-output models instead compute an internal 64×64 mask and differentiable moments before the classification head.

Direct models default to 40 geometry epochs and 30 classifier epochs. The baseline defaults to 50 segmentation epochs and 10 classifier epochs, using the existing project optimizers and normal (non-lens-swap) mode. All direct variants use the staged disjoint trainer; no pseudo-labels are created.

For a quick path/output check:

```bash
python -u -m preproc_experiments.ellipse_cls.run_real \
  --out-dir tmp/ellipse_real_smoke \
  --models baseline,early_roi_b0_128 \
  --geometry-epochs 1 --classifier-epochs 1 \
  --seg-epochs 1 --baseline-cls-epochs 1 \
  --max-train-ellipse 32 --max-train-cls 128 \
  --max-val-ellipse 16 --max-val-cls 128 \
  --timing-iters 2 --no-amp --no-pretrained
```

The `--max-*` options are only for smoke tests. In particular, the existing baseline evaluation functions still read the full validation CSVs, so limited-run metrics are not a fair comparison.

### SLURM on the A40

`scripts/preproc_ellipse_real_a40.sh` uses one node, `A40devel`, one GPU, one task, 8 CPUs, and a one-hour time limit. It activates the existing `job_new` environment and defaults to 8 CPU threads/workers:

```bash
sbatch scripts/preproc_ellipse_real_a40.sh
```

Useful variants:

```bash
MODELS="baseline,early_roi_b0_128,early_roi_b2_256" sbatch scripts/preproc_ellipse_real_a40.sh
SMOKE=1 sbatch scripts/preproc_ellipse_real_a40.sh
REUSE_EXISTING=1 sbatch scripts/preproc_ellipse_real_a40.sh
DRY_RUN=1 bash scripts/preproc_ellipse_real_a40.sh
```

Smoke mode uses one epoch, limited data, no AMP/pretrained weights, and writes to `tmp/ellipse_real_smoke` by default. The full grid may exceed the supplied one-hour limit; reduce `MODELS` or the epoch variables, or increase `#SBATCH --time` before submitting. `DRY_RUN=1` prints the exact Python command without activating conda or starting training.

The wrapper prefers `SLURM_SUBMIT_DIR` over `BASH_SOURCE`, because SLURM may execute a spooled copy of the script. It also accepts a `REPO_ROOT` override and checks for `preproc_experiments/ellipse_cls/run_real.py` before activating conda, printing the resolved repository path in the job output.

### Final five-fold comparison on A40medium

Submit the selected six-model comparison with:

```bash
sbatch scripts/preproc_ellipse_real_a40medium_5fold.sh
```

The script requests one `A40medium` GPU for 24 hours and defaults to folds `0,1,2,3,4` and exactly:

```text
baseline,moments_b0_128,early_roi_b0_128,early_roi_b0_256,moments_roi_b0_256,moments_roi_b0_128
```

Training uses batch size 256, evaluation uses batch size 64, and early stopping uses patience 5 for every stage. Memory was estimated with `saved_tensors_hooks` during actual geometry/classifier backward passes, including the staged frozen modules and losses. The estimate combines FP32 parameters, gradients and two Adam moments with the measured saved activations and a 2×/3× backward-workspace allowance. The worst selected stage is 256×256 geometry, with 37.53 MiB of saved activations per image:

| Training batch | Estimated peak with 2× allowance | Estimated peak with 3× allowance |
|---:|---:|---:|
| 128 | 9.40 GiB | 14.09 GiB |
| **256 (default)** | **18.78 GiB** | **28.16 GiB** |
| 512 | 37.55 GiB | 56.32 GiB |
| 1024 | 75.07 GiB | 112.61 GiB |

Thus 256 has substantial headroom on a 48 GB A40, while 1024 is not safe. These estimates cover only the selected B0 128/256 models; optional B1/B2 backbones and 384×384 inputs require a new measurement and a lower batch. Exact cuDNN workspaces and allocator fragmentation still require confirmation on the cluster. If OOM occurs, use `BATCH_SIZE=128`, then 64 or 32 if needed. The small ellipse folds also favor a lower batch for optimization: roughly 332 training ellipses provide only two batches per epoch at 256, versus three at 128 and six at 64. Use 128 or 64 if the larger batch underfits, especially with patience 5. All models and folds use the same settings within this final comparison; its training dynamics should not be compared directly with the earlier batch-32/patience-8 runs.

The multi-fold driver first trains or reuses baseline segmentation checkpoints for every home fold represented in the informative split (all five for the final run) in one shared asset directory. It then generates each informative frame's crops with the segmentation model for that frame's home fold. Fallback cropping is explicitly disabled. A completion marker is written only after all required home folds finish; missing checkpoints, fallback models, or incomplete crop assets are errors. Each outer fold subsequently reuses those shared assets for its baseline classifier and evaluation, while every direct model trains independently on that fold's disjoint ellipse/classification splits. Overriding `FOLDS` changes the outer comparison folds, not the required home-fold asset coverage.

Outputs are written incrementally:

- `fold_<n>/`: the existing per-fold checkpoints, metrics, predictions, and plot;
- `results.csv` and `results.json`: combined per-fold rows with a `fold` column;
- `summary.csv` and `summary.json`: per-model unweighted fold means, sample standard deviations (`ddof=1`), metric counts, and completion status;
- `runtime_tradeoff.png`: mean runtime-versus-PR-AUC/ROC-AUC plot, labeled partial until all requested model/fold rows exist;
- `status.json`: completed and missing models for each fold.

`REUSE_EXISTING=1` is the default so an interrupted 24-hour job can be resubmitted without retraining completed checkpoints. Use `REUSE_EXISTING=0` to retrain, `FOLDS` or `MODELS` to override the grid, `DRY_RUN=1 bash scripts/preproc_ellipse_real_a40medium_5fold.sh` to print the command, and `SMOKE=1` for a limited two-fold path check. Smoke metrics are not comparable. Completed checkpoints make a further resume possible if the job reaches its time limit.

The equivalent Python entry point is:

```bash
python -u -m preproc_experiments.ellipse_cls.run_real \
  --out-dir preproc_experiments/results/ellipse_real_5fold \
  --folds 0,1,2,3,4 \
  --models baseline,moments_b0_128,early_roi_b0_128,early_roi_b0_256,moments_roi_b0_256,moments_roi_b0_128 \
  --train-device cuda --amp --batch-size 256 --patience 5 --reuse-existing
```

### CPU evaluation and timing

Training and model selection use `--train-device` (CUDA on the A40). **Final held-out evaluation and every reported runtime use CPU models.** Baseline validation crops are regenerated on CPU for final evaluation rather than reusing the GPU training crops.

The timing loop uses batch size 1 and preloaded raw frames, so disk decoding is excluded. It includes:

- square padding, resize, normalization, and CLAHE where enabled;
- direct five-output inference and ellipse decoding; or
- baseline UNet inference, largest-CC/ellipse fitting, cropping, and classifier inference.

`--cpu-threads`, `--cv2-threads`, `--timing-frames`, `--timing-warmup`, and `--timing-iters` control and record the measurement. `--clahe/--no-clahe` applies only to direct models; the existing baseline always retains its CLAHE classifier transform. Each row records the actual setting as `timing_clahe`. Thus the times depend on the documented CPU setup, not on the GPU used for training.

### Outputs and reuse

The driver writes results incrementally after every model, so a long run leaves usable partial output:

- `results.csv` and `results.json`: metrics, parameters, checkpoints, resolved configs, and full-path `cpu_latency_ms`;
- `runtime_tradeoff.png`: labeled two-panel PR-AUC/ROC-AUC versus CPU-runtime plot with Pareto frontiers;
- `config.json` and `environment.json`: fold, grid, hardware, and thread settings;
- `models/`: checkpoints and histories;
- `eval/`: baseline summaries and direct per-image ellipse/classification predictions;
- `errors.json`: any model-specific runtime failures without discarding successful rows.

Add `--reuse-existing` to reload existing checkpoints and crops and repeat only evaluation/timing. Add `--no-reuse-existing` to return to the default training behavior. Baseline segmentation/classifier checkpoints are written during their training loops; a direct-model checkpoint is written after both direct stages finish, so an interrupted direct model must restart while completed baseline stages can be reused.

Validation DataLoaders are non-persistent by default. This prevents worker processes and pipe file descriptors from accumulating across epochs (`OSError: [Errno 24] Too many open files`). Only the geometry and classifier training loaders opt into persistent workers, and each is explicitly released followed by garbage collection at its stage boundary.

The real driver and its temporary-image end-to-end smoke test are covered by `tests/test_ellipse_cls_real.py`. No real fold or A40/CUDA run has been performed in the sandbox; the CPU path, checkpoint reuse, and a two-worker staged run have been verified. The real images and GPU/AMP path still need to be exercised on your machine.

### Android ONNX export

Export `early_roi_b0_128` as one decoded five-output ONNX model for the second Android model option:

```bash
python -u -m preproc_experiments.ellipse_cls.export_onnx \
  --checkpoint preproc_experiments/results/ellipse_real/models/early_roi_b0_128/direct_fold_0.pt \
  --out android/app/src/main/assets/early_roi_b0_128.onnx \
  --fold 0 --parity 8
```

For the five-fold run, use `preproc_experiments/results/ellipse_real_5fold/fold_0/models/early_roi_b0_128/direct_fold_0.pt`. The output layout is `[cx,cy,rx,ry,class_logit]`, normalized to the square-padded input. The class logit is not an ellipse objectness score. See `android/app/src/main/assets/README.md` for model selection, metadata, parity options, and mobile `RoiAlign` validation.

## Reproduction

Run from the repository root. The experiment used Python 3.12.16, torch 2.16.0+cpu, and torchvision 0.29.2+cpu.

```bash
python -m venv tmp/venv
tmp/venv/bin/pip install torch==2.16.0 torchvision==0.29.2 \
  --index-url https://download.pytorch.org/whl/cpu
tmp/venv/bin/pip install -r preproc_experiments/ellipse_cls/requirements.txt
```

NumPy and PyTorch seeds are fixed for each run, but `seed_everything` explicitly calls `torch.use_deterministic_algorithms(False)`. CUDA/cuDNN execution is therefore allowed to be nondeterministic, and `CUBLAS_WORKSPACE_CONFIG` is not required. This avoids the CuBLAS determinism warnings; repeated GPU runs and runtimes should not be expected to match bitwise.

Run the development configuration without test evaluation:

```bash
TMPDIR=$PWD/tmp TORCH_HOME=$PWD/tmp/torch HF_HOME=$PWD/tmp/hf \
tmp/venv/bin/python -u -m preproc_experiments.ellipse_cls.run \
  --config preproc_experiments/ellipse_cls/presets/disjoint_b0_256.json \
  --output-dir tmp/ellipse_dev --threads 5
```

Repeat the full train/validation/test protocol on a fresh confirmation seed:

```bash
TMPDIR=$PWD/tmp TORCH_HOME=$PWD/tmp/torch HF_HOME=$PWD/tmp/hf \
tmp/venv/bin/python -u -m preproc_experiments.ellipse_cls.run \
  --config preproc_experiments/ellipse_cls/presets/disjoint_b0_256.json \
  --output-dir tmp/ellipse_confirm_300 --threads 5 --seed 300 --evaluate-test
```

Use `--seed 400` for the second confirmation. Run CPU jobs sequentially when comparing latency. ImageNet weights are downloaded by torchvision on the first run; subsequent offline runs can set `HF_HUB_OFFLINE=1` with the existing cache.

Each run writes its resolved config, environment, CSV/JSON metrics, histories, checkpoints, and synthetic examples. To reload checkpoints and produce per-image metrics and a prediction panel:

```bash
TMPDIR=$PWD/tmp TORCH_HOME=$PWD/tmp/torch HF_HOME=$PWD/tmp/hf \
tmp/venv/bin/python -u -m preproc_experiments.ellipse_cls.report \
  --config tmp/ellipse_confirm_300/config.json \
  --direct-checkpoint tmp/ellipse_confirm_300/staged_early_roi_adapter.pt \
  --baseline-checkpoint tmp/ellipse_confirm_300/two_stage.pt \
  --output-dir tmp/ellipse_report --split test --threads 5
```

Run the tests with:

```bash
TMPDIR=$PWD/tmp TORCH_HOME=$PWD/tmp/torch HF_HOME=$PWD/tmp/hf HF_HUB_OFFLINE=1 \
  tmp/venv/bin/python -m pytest tests/test_ellipse_cls.py tests/test_ellipse_cls_real.py tests/test_preproc_experiments.py -q
```

Verification in the sandbox gave 15/15 passing ellipse tests. The combined run gave 30 passed, 1 skipped, and 2 failed: both failures are pre-existing TorchScript export tests (`test_export_torchscript_lite_roundtrip` and `test_export_parity_check_on_synthetic_val`) because torch 2.16.0+cpu exposes no `torch.jit.load`. The ONNX test skipped because `onnxruntime` is not installed. This experiment does not modify the export code.

After adding the real-data driver, the original and real-data ellipse suites gave **26 passed**, including SLURM header/syntax, dry-run command, and spooled-script submission-directory tests. A complete temporary-image smoke run also passed for baseline training, crop generation, direct staged training, CPU evaluation, full-path CPU timing, plot generation, and `--reuse-existing` checkpoint reuse. The final run including the existing preprocessing suite gave **41 passed, 1 skipped, and the same 2 pre-existing TorchScript failures**.

## Research references

- Direct ellipse parameter regression: [Ellipse R-CNN](https://arxiv.org/abs/2001.11584).
- Coordinate regression and spatial pooling: [CoordConv](https://arxiv.org/abs/1807.03247).
- Uncertainty-based multi-task weighting: [Kendall et al.](https://arxiv.org/abs/1705.07115).
- Gradient-based task balancing: [GradNorm](https://proceedings.mlr.press/v80/chen18a.html).
- Dynamic weight averaging and multi-task attention: [DWA/MTAN](https://shikun.io/projects/multi-task-attention-network).
- Missing/disjoint task supervision: [Joint-Task Regularization](https://arxiv.org/html/2404.01976v1) and [Knowledge Assembly](https://arxiv.org/html/2306.08839v1).
- Spatial regression with integral localization: [Spatial-Aware Regression for Keypoint Localization](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_Spatial-Aware_Regression_for_Keypoint_Localization_CVPR_2024_paper.pdf).

## Limits before real-data use

- Synthetic parity does not establish parity on the Paxos images; run the same disjoint protocol on real annotations next.
- Four values cannot represent arbitrary ellipse rotation.
- The selected head computes an internal dense mask despite its five-value external API.
- PR-AUC is threshold-independent; F1, accuracy, and score calibration require separate validation on real data.
- CPU timings are specific to the recorded thread count and software environment.
