# Three-object MCQA: single configuration

Seed 0; O1 = O2 = O3 = 2, Q = 8, AP = 11, AT = 26. Full GDAS uses `222222`. Both runs use the same dataset and SDAS checkpoint hashes; AT is shared. These are preliminary results for one configuration, not a layer or seed average.

## Results (%)

Each cell is SDAS → GDAS. The CSV contains the exact numerator and denominator for every metric, including subset metrics; JSON also contains accuracy values. Original diagnostic results are retained in the raw files.

### Controlled

| Variable | Direct IIA | Joint |
| --- | ---: | ---: |
| O1 | 98.25 → 99.75 | 83.75 → 99.00 |
| O2 | 98.75 → 99.00 | 75.00 → 97.50 |
| O3 | 98.00 → 98.75 | 70.25 → 98.50 |
| Q | 86.25 → 87.75 | 83.25 → 84.75 |
| AP | 98.50 → 98.25 | 98.50 → 97.75 |
| AT | 96.50 → 96.50 | 94.50 → 94.50 |

### Sensitive

| Variable | Direct IIA | Joint |
| --- | ---: | ---: |
| O1 | 99.50 → 99.00 | 87.50 → 96.50 |
| O2 | 99.50 → 99.25 | 84.00 → 98.75 |
| O3 | 98.50 → 98.00 | 80.75 → 95.75 |
| Q | 89.00 → 90.75 | 85.00 → 88.50 |
| AP | 99.25 → 98.50 | 99.00 → 98.00 |
| AT | 96.25 → 96.25 | 94.75 → 94.75 |

### Invariance

| Variable | Direct IIA | Joint |
| --- | ---: | ---: |
| O1 | 99.25 → 99.25 | 96.00 → 96.50 |
| O2 | 99.00 → 98.75 | 97.00 → 97.00 |
| O3 | 99.50 → 99.25 | 97.00 → 97.50 |
| Q | 96.50 → 96.75 | 93.75 → 95.00 |
| AP | 86.00 → 82.50 | 83.75 → 78.50 |
| AT | 97.25 → 97.25 | 96.25 → 96.25 |

## Files

- [SDAS metrics](SDAS/metrics.csv) ([JSON](SDAS/metrics.json), [settings](SDAS/settings.json))
- [Full GDAS metrics](GDAS_222222/metrics.csv) ([JSON](GDAS_222222/metrics.json), [settings](GDAS_222222/settings.json))

Only aggregate metrics and settings are included, not checkpoints, readouts or per-pair predictions.
