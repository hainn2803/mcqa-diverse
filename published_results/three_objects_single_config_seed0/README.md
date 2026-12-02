# Three-object MCQA: single configuration

Seed 0. O1 = O2 = O3 = L2, Q = L8, AP = L11, AT = L26. GDAS Full (`222222`). AT is shared with SDAS.

All scores are in %. Each cell is **SDAS → GDAS**.

## Direct IIA and joint accuracy

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| O1 IIA | 98.25 → 99.75 | 99.50 → 99.00 | 99.25 → 99.25 |
| O1 joint | 83.75 → 99.00 | 87.50 → 96.50 | 96.00 → 96.50 |
| O2 IIA | 98.75 → 99.00 | 99.50 → 99.25 | 99.00 → 98.75 |
| O2 joint | 75.00 → 97.50 | 84.00 → 98.75 | 97.00 → 97.00 |
| O3 IIA | 98.00 → 98.75 | 98.50 → 98.00 | 99.50 → 99.25 |
| O3 joint | 70.25 → 98.50 | 80.75 → 95.75 | 97.00 → 97.50 |
| Q IIA | 86.25 → 87.75 | 89.00 → 90.75 | 96.50 → 96.75 |
| Q joint | 83.25 → 84.75 | 85.00 → 88.50 | 93.75 → 95.00 |
| AP IIA | 98.50 → 98.25 | 99.25 → 98.50 | 86.00 → 82.50 |
| AP joint | 98.50 → 97.75 | 99.00 → 98.00 | 83.75 → 78.50 |
| AT IIA | 96.50 → 96.50 | 96.25 → 96.25 | 97.25 → 97.25 |
| AT joint | 94.50 → 94.50 | 94.75 → 94.75 | 96.25 → 96.25 |

## Interventional faithfulness

Readout is measured after the upstream intervention. Recipient same/different refers to the recipient's mediator value relative to the counterfactual mediator value.

### O1 intervention

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| Q readout | 86.25 → 99.75 | 89.75 → 99.00 | 99.50 → 100.00 |
| Q replay | 53.00 → 97.25 | 69.00 → 99.00 | 99.25 → 99.25 |
| Q restoration | 85.50 → 97.75 | 88.00 → 98.75 | 99.25 → 99.25 |
| Q recipient different | 59.50 → 93.25 | 72.00 → 94.00 | 87.00 → 89.25 |
| Q recipient same | 83.25 → 98.00 | 86.50 → 98.50 | 95.25 → 97.00 |
| AP readout | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| AP replay | 99.75 → 100.00 | 99.75 → 99.75 | 99.25 → 99.25 |
| AP restoration | 99.25 → 99.75 | 97.50 → 93.75 | 99.25 → 99.25 |
| AP recipient different | 99.75 → 100.00 | 99.75 → 100.00 | 98.25 → 98.00 |
| AP recipient same | 92.00 → 98.50 | 93.00 → 99.25 | 86.00 → 81.00 |
| AT readout | 97.50 → 99.50 | 97.50 → 98.00 | 97.00 → 97.00 |
| AT replay | 98.25 → 99.75 | 99.00 → 99.25 | 99.25 → 99.25 |
| AT restoration | 96.00 → 94.25 | 95.00 → 95.50 | 99.25 → 99.25 |
| AT recipient different | 97.75 → 99.00 | 99.00 → 99.00 | 96.25 → 96.25 |
| AT recipient same | 98.25 → 99.25 | 98.75 → 99.00 | 96.75 → 96.75 |

### O2 intervention

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| Q readout | 76.75 → 99.50 | 85.00 → 99.75 | 99.50 → 99.75 |
| Q replay | 31.75 → 95.00 | 51.50 → 96.50 | 99.25 → 99.00 |
| Q restoration | 58.50 → 84.75 | 70.75 → 86.50 | 99.25 → 98.50 |
| Q recipient different | 57.75 → 92.75 | 65.25 → 95.50 | 86.00 → 87.25 |
| Q recipient same | 85.25 → 99.50 | 90.75 → 98.75 | 94.75 → 96.25 |
| AP readout | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| AP replay | 99.25 → 100.00 | 99.75 → 99.50 | 99.25 → 99.25 |
| AP restoration | 99.25 → 99.75 | 98.50 → 97.00 | 99.25 → 98.75 |
| AP recipient different | 99.50 → 99.75 | 99.25 → 100.00 | 98.00 → 98.75 |
| AP recipient same | 93.00 → 99.75 | 93.50 → 96.50 | 85.50 → 84.50 |
| AT readout | 97.75 → 98.50 | 99.00 → 99.25 | 98.25 → 98.25 |
| AT replay | 98.75 → 99.25 | 99.75 → 99.00 | 99.25 → 99.00 |
| AT restoration | 95.50 → 94.25 | 93.50 → 93.50 | 99.25 → 99.00 |
| AT recipient different | 98.50 → 98.00 | 99.25 → 99.25 | 96.75 → 96.75 |
| AT recipient same | 98.75 → 99.25 | 99.75 → 99.00 | 97.75 → 97.75 |

### O3 intervention

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| Q readout | 73.00 → 100.00 | 82.75 → 98.50 | 99.00 → 99.50 |
| Q replay | 32.50 → 95.25 | 55.00 → 96.00 | 98.75 → 98.75 |
| Q restoration | 65.50 → 86.25 | 77.50 → 86.00 | 99.50 → 99.75 |
| Q recipient different | 49.00 → 94.50 | 62.00 → 92.75 | 88.25 → 88.75 |
| Q recipient same | 75.75 → 99.50 | 79.25 → 97.25 | 96.25 → 96.25 |
| AP readout | 100.00 → 100.00 | 100.00 → 100.00 | 99.75 → 100.00 |
| AP replay | 99.50 → 100.00 | 99.50 → 99.75 | 99.25 → 99.25 |
| AP restoration | 99.50 → 99.25 | 99.00 → 95.00 | 99.00 → 99.50 |
| AP recipient different | 99.25 → 99.75 | 98.50 → 100.00 | 98.75 → 98.75 |
| AP recipient same | 93.00 → 98.75 | 94.25 → 96.50 | 85.25 → 82.50 |
| AT readout | 97.00 → 99.00 | 98.00 → 97.75 | 98.50 → 98.50 |
| AT replay | 98.00 → 99.00 | 98.50 → 98.00 | 99.75 → 99.75 |
| AT restoration | 97.00 → 93.00 | 95.75 → 93.50 | 99.25 → 99.50 |
| AT recipient different | 98.75 → 98.50 | 98.00 → 97.00 | 96.75 → 96.75 |
| AT recipient same | 98.25 → 98.50 | 98.00 → 97.25 | 96.75 → 96.75 |

### Q intervention

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| AP readout | 94.25 → 95.50 | 96.50 → 97.25 | 99.25 → 100.00 |
| AP replay | 94.00 → 96.00 | 96.00 → 97.00 | 93.50 → 92.00 |
| AP restoration | 99.75 → 100.00 | 99.00 → 99.75 | 99.25 → 99.25 |
| AP recipient different | 92.00 → 94.50 | 94.25 → 94.75 | 97.25 → 97.00 |
| AP recipient same | 70.25 → 72.50 | 72.75 → 75.25 | 81.00 → 75.75 |
| AT readout | 90.50 → 92.50 | 90.50 → 92.00 | 96.75 → 97.25 |
| AT replay | 89.25 → 90.25 | 91.50 → 92.00 | 96.50 → 96.50 |
| AT restoration | 99.50 → 99.50 | 97.75 → 98.00 | 100.00 → 99.75 |
| AT recipient different | 87.50 → 88.25 | 89.25 → 90.50 | 95.75 → 95.25 |
| AT recipient same | 88.25 → 89.25 | 88.00 → 91.50 | 97.50 → 97.50 |

### AP intervention

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| AT readout | 98.75 → 98.00 | 99.25 → 98.25 | 86.75 → 81.00 |
| AT replay | 98.25 → 98.75 | 99.25 → 98.50 | 85.50 → 81.00 |
| AT restoration | 96.50 → 96.75 | 97.00 → 96.50 | 98.50 → 97.50 |
| AT recipient different | 98.50 → 98.50 | 99.25 → 98.25 | 86.25 → 81.00 |
| AT recipient same | 98.25 → 98.25 | 99.25 → 98.00 | 85.25 → 77.75 |

## Full results

- [SDAS](SDAS/metrics.csv) ([JSON](SDAS/metrics.json), [settings](SDAS/settings.json))
- [GDAS Full](GDAS_222222/metrics.csv) ([JSON](GDAS_222222/metrics.json), [settings](GDAS_222222/settings.json))
