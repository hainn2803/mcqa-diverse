# Three-object MCQA (SDAS / GDAS)

We use Llama-3.1-8B to study the following causal chain:

```text
(O1, O2, O3) -> Q -> AP -> AT -> Y
```

## Variables

Example prompt:

```text
The ball is red.
The car is blue.
The cup is green.

Which color is the ball?

H. blue
K. red
A. green
F. yellow

Answer:
```

| Variable | Meaning | Intervention position |
| --- | --- | --- |
| O1 | Object in the first sentence (ball) | Object token in sentence 1 |
| O2 | Object in the second sentence (car) | Object token in sentence 2 |
| O3 | Object in the third sentence (cup) | Object token in sentence 3 |
| Q | Token distance from the queried object in the question to its matching object in the context (here, slot 1) | Queried object token, not the question mark |
| AP | Position of the correct option (here, 1, zero-based) | All four option color tokens |
| AT | Correct answer letter (here, K) | Last token of the prompt |
| Y | Output of the model | |

O1, O2 and O3 are object identities, not colors. Q is a relative position (measured in tokens), not the identity or color of the queried object. We use the last subtoken for each position.

## Dataset

Each prompt has three different objects sampled from 12 objects, three different colors sampled from 8 colors, and four options (including one distractor). The option order is random, and the four labels are sampled from A–Z.

Each pair shares the same set of objects and the same four option colors. Colors assigned to the sentences, option order and answer labels can differ between base and source.

### Controlled training pairs

For each variable, we generate its own bank of base/source pairs.

- **O1:** swap the object in sentence 1 with the object in sentence 2 or 3.
- **O2:** same idea, but sentence 2 is the anchor.
- **O3:** sentence 3 is the anchor.

For O training, the base question asks about one of the two swapped objects. In the source, we resample colors, options and labels, and change the question to ask about the object in the same slot as the base. Q, AP and AT are kept the same between base and source. We patch both swapped object positions using the anchor's handle, so the counterfactual still has three distinct objects. For example, swapping ball and car in the base context above changes the answer from K (red) to H (blue), with the base question and colors fixed.

- **Q:** swap the entire sentence containing the queried object with another sentence. Keep the question, object-color mapping, options and labels fixed. For example, move "The ball is red." to sentence 2. The clean answer is still K, but Q now points to slot 2. Patching this Q into the original base should give H (blue). We balance the six possible directed slot transitions after clean filtering.
- **AP:** keep the objects and Q fixed. Resample source colors, options and labels so AP changes but AT stays the same. Patching AP should select the letter at the source AP in the base options.
- **AT:** keep the objects, Q and AP fixed. Resample source colors, options and labels so AT changes. Patching AT should give the source answer letter, even if it is not one of the base labels.

In all controlled pairs, the counterfactual answer differs from the base answer. To get the counterfactual target, we replace the intervened variable(s) in the base with their source values and compute the downstream variables using the base's remaining inputs.

### Test pairs

| Bank | How we generate it |
| --- | --- |
| Controlled | Same rules as training, on held-out prompts. |
| Sensitive | The intervened variable(s) differ. Other variables are free to change; the counterfactual answer may change or stay the same. |
| Invariance | The intervened variable has the same value in base and source. Other variables are free to change. The counterfactual answer should stay the same. |

For O invariance, we patch only the anchor position (same object identity). For O sensitive, we patch the two swapped positions.

We only keep pairs for which the model answers both clean prompts correctly (among A–Z). We also keep a fixed tokenizer layout, so Q has three possible token distances. Train/cal/test are disjoint by full prompt hash, not by object or color vocabulary.

## How to run

Use a Python 3.12 environment with PyTorch, Transformers and access to the Llama-3.1-8B weights. Run from this repo.

### 1. Generate the dataset

```bash
python mcqa_dataset_3objects.py \
    --output data_mcqa_3objects_v4_full_balanced_seed0 \
    --seed 0 --split-seed 0 \
    --n-train 800 --n-cal 400 --n-test 400 \
    --max-candidates 500000
```

Sizes are per variable/bank, after clean filtering. The grid uses all 800 controlled training pairs and 400 controlled calibration pairs, but only the first 200 pairs from each IF test bank. The generator also creates diagnostic banks for Q/AP; the grid does not evaluate them.

### 2. Train and evaluate

```bash
OUTPUT=results_mcqa_3objects_grid_test200_seed0 \
bash run_3objects_grid.sh \
    --o-layers 0 1 2 3 \
    --q-layers 8 \
    --ap-layers 11 12 13 \
    --at-layers 24 25 26 27 28 29 30 \
    --epochs 20
```

This runs 84 layer configurations for SDAS and the three GDAS versions. O1–O3 have separate handles but use the same layer. We require O < Q < AP < AT (zero-based layer indices).

The script trains missing SDAS handles first, then evaluates SDAS and trains/evaluates GDAS. GDAS trains backward: reuse AT from SDAS, train AP, then Q, then O1/O2/O3. Downstream handles are frozen. SDAS uses direct answer loss; GDAS adds downstream losses.

| Method | Weights | Extra losses |
| --- | --- | --- |
| SDAS | — | None |
| Original | 22-0022-000022 | Replay and readout for the immediate downstream variable |
| Readout | 02-0002-000002 | Readout for the immediate downstream variable |
| Full | 22-2222-222222 | Replay and readout for all downstream variables |

The three groups correspond to AP, Q and O. Within each group, weights are (replay, readout), from the farthest to the nearest downstream variable.

Defaults: dim 128, SDAS 20 epochs, LR 0.01. The grid's `--epochs` sets GDAS epochs; SDAS uses its own saved settings (20 epochs for a fresh grid). Use `--methods original` to run only GDAS Original, or `--methods SDAS` for the baseline. 

### 3. Run the original single configuration

For the first experiment, we used one fixed layer configuration:

```text
O1 = O2 = O3 = 2
Q  = 8
AP = 11
AT = 26
```

To reproduce that setup:

```bash
bash run_3objects_sdas_gdas.sh
```

This script generates the dataset if needed, runs the SDAS candidate layer sweep, then evaluates SDAS and trains/evaluates Full GDAS (`222222`) on this one configuration. The config is saved in `if_config_3objects.json`.

Results:

- SDAS handles: `results_mcqa_3objects_v4_full_balanced_sdas_seed0/`
- SDAS IF: `results_mcqa_3objects_v4_full_balanced_if_seed0/`
- GDAS: `results_mcqa_3objects_v4_full_balanced_gdas_222222_seed0/`

The results of this fixed configuration are available [here](published_results/three_objects_single_config_seed0/README.md) (SDAS and Full GDAS).

### 4. Results and resume

```text
results_mcqa_3objects_v4_full_balanced_sdas_seed0/
    trained_handles/<variable>_L<layer>/das.pt

results_mcqa_3objects_grid_test200_seed0/
    cache/
        trained_handles/<variable>_L<layer>/<hash>/das.pt
        readouts/
        eval/
    SDAS/
    GDAS_22-0022-000022/
    GDAS_02-0002-000002/
    GDAS_22-2222-222222/
```

Each method has one folder per configuration with `metrics.json`, `metrics.csv`, and `settings.json` (including the actual checkpoint paths). The grid reports IIA, readout, joint, replay, restoration and recipient metrics on controlled, sensitive and invariance banks. No per-pair prediction files are saved by the grid.

Run the same command to resume. Keep the same output, dataset, code and training settings. To add layers, just extend the layer lists in the command. The grid reuses compatible handles and completed evaluations. Do not run two processes writing to the same output folder.

The internal names `O1_swap`, `O2_swap`, `O3_swap` are kept for compatibility with existing banks and checkpoints.

For a different seed, use `SEED=1` and a separate output folder; the script can generate the missing dataset automatically. See [grid notes](README_grid_3objects.md) for more options and [four-object experiments](README_4objects.md) for the other setup.
