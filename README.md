# Two-object MCQA (SDAS / GDAS)

Standalone adaptation of `hainn2803/plot_extension`, branch `gradual-das-mcqa`. The original repo is not modified. The layout follows the original MCQA generator, loader, frozen network, DAS helpers, SDAS grid, GDAS efficient trainer, and saved-handle IF evaluator. Common code is shared to make SDAS/GDAS initialization and batches identical, not hidden in a monolithic runner.

## Files

- `mcqa_generation.py`: construct base/source prompts, explicit pair types and all intervention targets; generate dataset on CPU, before any model loading.
- `mcqa_load_randomized.py`: load generated rows; select controlled/mixed/sensitive pairs; filter both clean prompts for correct answers; create shared factual readout banks.
- `mcqa_neural_net.py`: load frozen Llama 3.1 8B, find token positions, forward hooks for capture and swap.
- `mcqa_gradual_das.py`: learned orthogonal subspace, readout training, checkpoint paths.
- `mcqa_train_grid_standard_das.py`: independent all-layer SDAS sweep.
- `mcqa_train_gradual_efficient_v2.py`: train GDAS backward with frozen downstream handles.
- `mcqa_train_common.py`: direct loss, GDAS loss, calibration, training loop, checkpoint/resume and layer selection shared by both trainers.
- `mcqa_eval_core_faithfulness.py`, `mcqa_eval_saved_all_layers.py`: original IF metrics, no additional evaluation.
- `mcqa_config.py`, `mcqa_utils.py`: CLI and small helpers.
- `test_pipeline.py`, `run_experiments.sh`: smoke test and multi-seed driver.

## 1. Dataset generation (CPU)

20 object names produce 190 unordered object pairs. Within each contrastive pair, the ordered object identities are fixed; across examples, assignment to C1/C2 is randomized independently of sentence order. For each split and pair type, generation cycles through shuffled object pairs before reuse, sampling ordered color combinations (including equal colors) from a split-specific four-color option set. Controlled pair constructors enforce their original causal-variable constraints. The original 12-color vocabulary and color-set-disjoint splitting are unchanged. This is balanced object-pair coverage before clean filtering, not a full Cartesian product or an object-disjoint split. Regenerate data and train fresh handles; old ball/car datasets and checkpoints are not compatible.


```bash
python mcqa_generation.py
```

Outputs `randomized_two_object_mcqa_diverse/{train,validation,test}.jsonl` (one base/source pair per line). Unlike the original HF DatasetDict, JSONL needs no `datasets` package. Every row contains prompts, base/source factual values, and targets for intervening on each of C1/C2/C_chosen/AP/AT. All 4 colors occur once in the options, both object colors belong to that set, and base/source share the set. Train/validation/test are disjoint by unordered four-color set. Data generation seed is fixed separately from training seeds. Default 3000 candidate pairs per type for train and 1200 per type for validation/test. These are raw candidate counts, not final bank sizes.

Pair types (assert exactly these SCM variables differ):

| Type | Construction |
|---|---|
| C1_only | Change object_1 color; keep chosen color, AP and AT constant. For sensitive examples, ask object_1 in base with both facts the same color, ask object_2 in source. Also generate unselected ball-color changes for mixed testing. |
| C2_only | Same for object_2. |
| C_chosen_only | Change queried object, swap option colors so AP and AT stay fixed. |
| AP_only | Move correct option and its letter together. |
| AT_only | Replace correct letter by a novel unused letter, matching the original no-distractor setting. |
| AP_AT | Swap option colors, keep labels fixed. |
| C_chosen_AP_AT | Change queried object while keeping facts/options fixed. |
| C1_C_chosen_AP_AT | Change selected object_1 color, keep other fact and options fixed. |
| C2_C_chosen_AP_AT | Same for object_2. |

Controlled train/cal and controlled test select `var_only` pairs whose intervention changes Y. Mixed test samples a balanced mixture of all 9 pair types; sensitive test samples the union after filtering for Y-changing interventions. Sizes default to 1000/400/400 per variable (after clean filtering). If insufficient correct rows are available, generate more candidate rows. Both methods use identical cached banks for the same seed and data/settings. Shared readout prompts come from clean-correct factual bases in train/validation.

SCM intervention uses the base query and base options: `target(base, source, var) = scm(base, {var: scm(source)[var]})`.

## 2. Positions

C1: object_1 fact color; C2: object_2 fact color; C_chosen: `?`; AP: concatenation of the four option color positions; AT: last prompt token `(`. Positions are derived from character spans, independently for base/source. For multi-token colors use last overlapping token. The model is frozen. Llama 3.1 8B (base), BF16, full-vocabulary output scoring by default. The implementation uses zero-based block outputs.

## 3. Train SDAS

```bash
CUDA_VISIBLE_DEVICES=0 python mcqa_train_grid_standard_das.py --seed 0
```

5 independent handles per layer (32 layers on Llama 3.1 8B). For a small smoke test:

```bash
python test_pipeline.py
python mcqa_train_grid_standard_das.py --root smoke --seed 0 \
  --c1-layers 0 --c2-layers 0 --c-chosen-layers 4 --ap-layers 12 --at-layers 28 \
  --train-size 16 --cal-size 8 --test-size 8 --readout-train-size 32 --readout-val-size 16 \
  --epochs 1 --readout-epochs 2 --dim 8 --train-batch-size 1 --batch-size 2
```

SDAS minimizes direct Y cross-entropy. Save best direct calibration IIA basis; fit a linear readout on its projected factual states. Checkpoint and readout stored separately, and `summary.csv` updated each handle.

## 4. Train GDAS

```bash
CUDA_VISIBLE_DEVICES=0 python mcqa_train_gradual_efficient_v2.py --seed 0 --method 222222
```

Promising layers are selected from SDAS `cal_iia >= max_cal_iia - 0.05` by default; override via `--c1-layers`, `--c2-layers`, `--c-chosen-layers`, `--ap-layers`, `--at-layers` (e.g. `0,1` or `4-8`). Strict order `max(C1,C2) < C_chosen < AP < AT`; C1 and C2 may share the same layer. `--max-configs` guards against very large grids. Use identical layer ranges in every method's evaluation. For final 5-seed experiments, explicitly fix promising layer lists if desired.

AT reused from SDAS; AP conditioned on AT; C_chosen conditioned on AP/AT; C1 and C2 independently conditioned on C_chosen/AP/AT. GDAS = direct CE + weighted downstream mediator replay CE + readout CE. Select epoch by minimum of enabled calibration accuracies, as in MCQA. Same initialization and batch order for SDAS and GDAS at each variable/layer/seed. Checkpoint signatures include dataset hashes, training settings and frozen dependencies. No changes to proposed IF objectives.

Six-digit method strings retain the preceding two-object implementation's interpretation: `(replay_1, readout_1, replay_2, readout_2, replay_3, readout_3)`, by downstream distance. AP uses first pair, C_chosen first two, C1/C2 all three. This is a deeper-graph extension of the original six coefficients, not the identical original AP/AT/C coefficient assignment. Available methods: `020202`, `202020`, `222200`, `222222`.

## 5. Evaluate

```bash
python mcqa_eval_saved_all_layers.py --seed 0 --method standard
python mcqa_eval_saved_all_layers.py --seed 0 --method 222222
```

Only original proposed IF families: marginal/joint correctness, downstream mediator replay, restoration. Output metrics use the MCQA naming (`Y_after_C1`, `C_chosen_after_C1`, `Joint_C1_C_chosen_AP_AT_Y_after_C1`, `Y_via_C_chosen_replay`, `Y_restored_via_C_chosen`, etc.). Clean accuracies are diagnostics. No separate selector/preservation metrics. Evaluation uses the same test banks for both methods.

For all seeds/methods:

```bash
SEEDS="0 1 2 3 4" METHODS="standard" bash run_experiments.sh
SEEDS="0 1 2 3 4" METHODS="020202 202020 222200 222222" bash run_experiments.sh
STAGE=eval SEEDS="0 1 2 3 4" bash run_experiments.sh
```

Defaults: dimension 128, 20 epochs, learning rate 0.01, full-vocab logits, readout train/val 1300/520. Use an existing PyTorch/Transformers/Accelerate env and HF access. Keep batch size and all settings consistent across methods. `--force` retrains handles other than GDAS shared AT. Change `--root` for incompatible settings. GPU OOM: reduce train batch size to 1 and keep settings aligned.

## Output layout

```
runs_two_object_mcqa_diverse/
  banks/
  sdas_seed_0/
    trained_handles/AT_L28/das_at.pt
    trained_handles/AT_L28/at_readout_LogisticRegression.pt
    summary.csv
    evaluation/<config>/metrics.csv
  gdas_222222_seed_0/
    trained_handles/AP_L12_AT_L28/das_ap.pt
    trained_handles/AP_L12_AT_L28/ap_readout_LogisticRegression.pt
    summary.csv
    evaluation/<config>/metrics.csv
```

Validation: offline dataset generation, exact SCM pair-type assertions, span checks, CPU mock SDAS/GDAS training, checkpoint reuse, readout fitting and IF evaluation tested. Real Llama weights, tokenizer and CUDA execution have not been tested here. No plotting scripts included.
