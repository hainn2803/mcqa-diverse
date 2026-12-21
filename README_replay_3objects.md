# Conditional replay for three-object MCQA

Run from the repository on Tufts with the original dataset and checkpoints available.
The submission script checks every requested run before submitting any GPU jobs.

```bash
bash submit_mcqa_3objects_replay.sh --check
bash submit_mcqa_3objects_replay.sh
# After the jobs finish
python read_mcqa_3objects_replay.py
```

The default sweep uses seed 0 and submits 12 single-GPU jobs, one per method
(SDAS, GDAS-R, GDAS-O) and dimension (32, 64, 128, 256). Each job uses the 27
configurations with O1/O2/O3 at the same layer in {0, 2, 4}, Q at 8, AP in
{10, 12, 14}, and AT in {24, 27, 30}. No training or readout fitting is performed.

To run just one job or change the time limit, use e.g.

```bash
DIM=32 METHOD=SDAS WALLTIME=01:00:00 bash submit_mcqa_3objects_replay.sh
python read_mcqa_3objects_replay.py --dim 32 --method SDAS
```

The input root defaults to `results_mcqa_3objects_independent`. The evaluator
reads checkpoint paths from each configuration's `settings.json` under
`dim<k>/<method>/`. It uses the complete original TEST banks (400 pairs per
bank in this sweep). Supply `--dataset DIR` to select the directory containing
`metadata.json` if the dataset is elsewhere. The launcher accepts `PYTHON`
to override the Tufts MCQA interpreter and `--batch-size` to adjust GPU memory.

## Eligibility and targets

- Controlled and Sensitive use the pairs for which the clean prediction matches
  the base answer, the counterfactual answer differs from the base answer, and
  the direct intervention predicts the counterfactual answer. The model chooses
  among A–Z. Eligibility is determined separately for each upstream handle.
- Invariance uses all pairs as in the restoration evaluation. The counterfactual
  must equal the base answer.
- Both metrics replay only the mediator state captured after the direct patch.
  B-Replay uses a fresh base prompt and the counterfactual answer. E-Replay uses
  a different recipient whose mediator value differs from the target, and
  recomputes the answer using the recipient's own context with the target
  mediator value. Recipients follow the original grid's sampling order before
  filtering, independent of the new forward batch size.

## Outputs

`results_mcqa_3objects_replay/dim<k>/<method>/seed0/per_config.csv` includes
the total, eligible, and correct counts for each path. The `banks/` files
store pair IDs and eligible indices. Rerun the same command to resume completed
banks, or use `--force` to recompute them. Use a separate `--out DIR` for an
independent run and pass that path to the reader with `--root DIR`.

The reader writes `report/seed0/dim<k>.csv` and `dim<k>_per_config.csv`
under the replay output root. It averages O1, O2 and O3 equally in each
configuration, then computes the mean and population SD over configurations.
Empty denominators yield undefined scores. The reader shows coverage and
leaves the aggregate blank when any required score is undefined. Compare
eligible counts alongside accuracies because methods can succeed on different pairs.
