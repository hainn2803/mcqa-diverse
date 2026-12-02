# Three-object MCQA: single configuration

Seed 0; O1 = O2 = O3 = 2, Q = 8, AP = 11, AT = 26. Full GDAS uses `222222`. Same dataset and SDAS checkpoint hashes; AT is shared. Results for one configuration, not an average over layers or seeds.

## IF results (%)

Each cell is **SDAS → GDAS**. All aggregate IF metrics are shown below, including readouts, replay, restoration, recipient transfer and joint metrics. The subset tables include counterfactual-changed/unchanged and conditional restoration scores. A dash means no examples in that subset. Raw metric names are kept except for the `_swap` suffix in object names.

### O1 intervention

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_O1` | 98.25 → 99.75 | 99.50 → 99.00 | 99.25 → 99.25 |
| `direct_iia` | 98.25 → 99.75 | 99.50 → 99.00 | 99.25 → 99.25 |
| `clean_base_acc` | 100.00 → 100.00 | 99.00 → 99.00 | 99.25 → 99.25 |
| `clean_source_acc` | 99.75 → 99.75 | 100.00 → 100.00 | 99.00 → 99.00 |
| `Y_raw_after_O1` | 98.50 → 99.50 | 99.25 → 99.00 | 99.00 → 99.00 |
| `O1_clean_base` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O1_clean_base_anchor` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O1_clean_base_partner` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O1_clean_source` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O1_clean_source_anchor` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O1_clean_source_partner` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O1_after_O1` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O1_after_O1_anchor` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O1_after_O1_partner` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `Q_clean_base` | 99.50 → 99.50 | 99.25 → 99.25 | 99.50 → 100.00 |
| `Q_clean_source` | 100.00 → 100.00 | 99.75 → 99.50 | 99.75 → 100.00 |
| `Q_after_O1` | 86.25 → 99.75 | 89.75 → 99.00 | 99.50 → 100.00 |
| `AP_clean_base` | 99.75 → 99.75 | 100.00 → 99.75 | 100.00 → 100.00 |
| `AP_clean_source` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `AP_after_O1` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `AT_clean_base` | 98.25 → 98.25 | 97.00 → 97.00 | 97.00 → 97.00 |
| `AT_clean_source` | 97.75 → 97.75 | 98.00 → 98.00 | 99.00 → 99.00 |
| `AT_after_O1` | 97.50 → 99.50 | 97.50 → 98.00 | 97.00 → 97.00 |
| `Y_via_Q_replay` | 53.00 → 97.25 | 69.00 → 99.00 | 99.25 → 99.25 |
| `Y_restored_via_Q` | 85.50 → 97.75 | 88.00 → 98.75 | 99.25 → 99.25 |
| `Joint_Q_Y_after_O1` | 84.50 → 99.50 | 89.25 → 98.00 | 98.75 → 99.25 |
| `Joint_Q_Y_via_Q_replay` | 50.50 → 97.00 | 67.75 → 98.00 | 98.75 → 99.25 |
| `Joint_Q_Y_restored_via_Q` | 71.50 → 97.25 | 79.50 → 97.00 | 98.75 → 99.25 |
| `Y_after_Q_replay_recipient_different` | 59.50 → 93.25 | 72.00 → 94.00 | 87.00 → 89.25 |
| `Joint_Q_Y_after_Q_replay_recipient_different` | 55.25 → 93.00 | 68.25 → 93.25 | 86.75 → 89.25 |
| `Y_after_Q_replay_recipient_same` | 83.25 → 98.00 | 86.50 → 98.50 | 95.25 → 97.00 |
| `Joint_Q_Y_after_Q_replay_recipient_same` | 75.00 → 97.75 | 81.00 → 97.50 | 94.75 → 97.00 |
| `Y_via_AP_replay` | 99.75 → 100.00 | 99.75 → 99.75 | 99.25 → 99.25 |
| `Y_restored_via_AP` | 99.25 → 99.75 | 97.50 → 93.75 | 99.25 → 99.25 |
| `Joint_AP_Y_after_O1` | 98.25 → 99.75 | 99.50 → 99.00 | 99.25 → 99.25 |
| `Joint_AP_Y_via_AP_replay` | 99.75 → 100.00 | 99.75 → 99.75 | 99.25 → 99.25 |
| `Joint_AP_Y_restored_via_AP` | 97.50 → 99.50 | 97.00 → 93.25 | 99.25 → 99.25 |
| `Y_after_AP_replay_recipient_different` | 99.75 → 100.00 | 99.75 → 100.00 | 98.25 → 98.00 |
| `Joint_AP_Y_after_AP_replay_recipient_different` | 99.75 → 100.00 | 99.75 → 100.00 | 98.25 → 98.00 |
| `Y_after_AP_replay_recipient_same` | 92.00 → 98.50 | 93.00 → 99.25 | 86.00 → 81.00 |
| `Joint_AP_Y_after_AP_replay_recipient_same` | 92.00 → 98.50 | 93.00 → 99.25 | 86.00 → 81.00 |
| `Y_via_AT_replay` | 98.25 → 99.75 | 99.00 → 99.25 | 99.25 → 99.25 |
| `Y_restored_via_AT` | 96.00 → 94.25 | 95.00 → 95.50 | 99.25 → 99.25 |
| `Joint_AT_Y_after_O1` | 97.00 → 99.25 | 97.00 → 97.50 | 96.50 → 96.50 |
| `Joint_AT_Y_via_AT_replay` | 96.75 → 99.25 | 96.75 → 97.75 | 96.50 → 96.50 |
| `Joint_AT_Y_restored_via_AT` | 93.00 → 93.50 | 92.00 → 93.25 | 96.50 → 96.50 |
| `Y_after_AT_replay_recipient_different` | 97.75 → 99.00 | 99.00 → 99.00 | 96.25 → 96.25 |
| `Joint_AT_Y_after_AT_replay_recipient_different` | 96.25 → 98.50 | 96.75 → 97.75 | 94.75 → 94.75 |
| `Y_after_AT_replay_recipient_same` | 98.25 → 99.25 | 98.75 → 99.00 | 96.75 → 96.75 |
| `Joint_AT_Y_after_AT_replay_recipient_same` | 96.25 → 98.75 | 97.00 → 97.75 | 95.25 → 95.25 |
| `Joint_O1_Q_AP_AT_Y_after_O1` | 83.75 → 99.00 | 87.50 → 96.50 | 96.00 → 96.50 |
| `joint` | 83.75 → 99.00 | 87.50 → 96.50 | 96.00 → 96.50 |

<details>
<summary>Subset and conditional metrics</summary>

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_O1__cf_changed` | 98.25 → 99.75 | 99.20 → 99.20 | — → — |
| `Y_after_O1__cf_unchanged` | — → — | 100.00 → 98.66 | 99.25 → 99.25 |
| `direct_iia__cf_changed` | 98.25 → 99.75 | 99.20 → 99.20 | — → — |
| `direct_iia__cf_unchanged` | — → — | 100.00 → 98.66 | 99.25 → 99.25 |
| `Y_raw_after_O1__cf_changed` | 98.50 → 99.50 | 98.80 → 99.20 | — → — |
| `Y_raw_after_O1__cf_unchanged` | — → — | 100.00 → 98.66 | 99.00 → 99.00 |
| `O1_after_O1__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O1_after_O1__cf_unchanged` | — → — | 100.00 → 100.00 | 100.00 → 100.00 |
| `O1_after_O1_anchor__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O1_after_O1_anchor__cf_unchanged` | — → — | 100.00 → 100.00 | 100.00 → 100.00 |
| `O1_after_O1_partner__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O1_after_O1_partner__cf_unchanged` | — → — | 100.00 → 100.00 | — → — |
| `Q_after_O1__cf_changed` | 86.25 → 99.75 | 83.67 → 98.80 | — → — |
| `Q_after_O1__cf_unchanged` | — → — | 100.00 → 99.33 | 99.50 → 100.00 |
| `AP_after_O1__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `AP_after_O1__cf_unchanged` | — → — | 100.00 → 100.00 | 100.00 → 100.00 |
| `AT_after_O1__cf_changed` | 97.50 → 99.50 | 96.41 → 97.61 | — → — |
| `AT_after_O1__cf_unchanged` | — → — | 99.33 → 98.66 | 97.00 → 97.00 |
| `Y_via_Q_replay__cf_changed` | 53.00 → 97.25 | 50.60 → 98.41 | — → — |
| `Y_via_Q_replay__cf_unchanged` | — → — | 100.00 → 100.00 | 99.25 → 99.25 |
| `Y_restored_via_Q__cf_changed` | 85.50 → 97.75 | 80.88 → 98.41 | — → — |
| `Y_restored_via_Q__cf_unchanged` | — → — | 100.00 → 99.33 | 99.25 → 99.25 |
| `Joint_Q_Y_after_O1__cf_changed` | 84.50 → 99.50 | 82.87 → 98.01 | — → — |
| `Joint_Q_Y_after_O1__cf_unchanged` | — → — | 100.00 → 97.99 | 98.75 → 99.25 |
| `Joint_Q_Y_via_Q_replay__cf_changed` | 50.50 → 97.00 | 48.61 → 97.21 | — → — |
| `Joint_Q_Y_via_Q_replay__cf_unchanged` | — → — | 100.00 → 99.33 | 98.75 → 99.25 |
| `Joint_Q_Y_restored_via_Q__cf_changed` | 71.50 → 97.25 | 67.33 → 96.41 | — → — |
| `Joint_Q_Y_restored_via_Q__cf_unchanged` | — → — | 100.00 → 97.99 | 98.75 → 99.25 |
| `Y_restored_via_Q__mediator_changed` | 85.50 → 97.75 | 80.88 → 98.41 | — → — |
| `Y_restored_via_Q__direct_correct` | 85.24 → 97.74 | 88.19 → 98.99 | 100.00 → 100.00 |
| `Y_after_Q_replay_recipient_different__cf_changed` | 59.50 → 93.25 | 62.55 → 94.42 | — → — |
| `Y_after_Q_replay_recipient_different__cf_unchanged` | — → — | 87.92 → 93.29 | 87.00 → 89.25 |
| `Joint_Q_Y_after_Q_replay_recipient_different__cf_changed` | 55.25 → 93.00 | 56.57 → 93.63 | — → — |
| `Joint_Q_Y_after_Q_replay_recipient_different__cf_unchanged` | — → — | 87.92 → 92.62 | 86.75 → 89.25 |
| `Y_after_Q_replay_recipient_same__cf_changed` | 83.25 → 98.00 | 80.08 → 98.41 | — → — |
| `Y_after_Q_replay_recipient_same__cf_unchanged` | — → — | 97.32 → 98.66 | 95.25 → 97.00 |
| `Joint_Q_Y_after_Q_replay_recipient_same__cf_changed` | 75.00 → 97.75 | 71.31 → 97.21 | — → — |
| `Joint_Q_Y_after_Q_replay_recipient_same__cf_unchanged` | — → — | 97.32 → 97.99 | 94.75 → 97.00 |
| `Y_via_AP_replay__cf_changed` | 99.75 → 100.00 | 99.60 → 100.00 | — → — |
| `Y_via_AP_replay__cf_unchanged` | — → — | 100.00 → 99.33 | 99.25 → 99.25 |
| `Y_restored_via_AP__cf_changed` | 99.25 → 99.75 | 97.61 → 98.41 | — → — |
| `Y_restored_via_AP__cf_unchanged` | — → — | 97.32 → 85.91 | 99.25 → 99.25 |
| `Joint_AP_Y_after_O1__cf_changed` | 98.25 → 99.75 | 99.20 → 99.20 | — → — |
| `Joint_AP_Y_after_O1__cf_unchanged` | — → — | 100.00 → 98.66 | 99.25 → 99.25 |
| `Joint_AP_Y_via_AP_replay__cf_changed` | 99.75 → 100.00 | 99.60 → 100.00 | — → — |
| `Joint_AP_Y_via_AP_replay__cf_unchanged` | — → — | 100.00 → 99.33 | 99.25 → 99.25 |
| `Joint_AP_Y_restored_via_AP__cf_changed` | 97.50 → 99.50 | 96.81 → 97.61 | — → — |
| `Joint_AP_Y_restored_via_AP__cf_unchanged` | — → — | 97.32 → 85.91 | 99.25 → 99.25 |
| `Y_restored_via_AP__mediator_changed` | 99.25 → 99.75 | 97.61 → 98.41 | — → — |
| `Y_restored_via_AP__direct_correct` | 99.24 → 99.75 | 97.49 → 94.19 | 100.00 → 100.00 |
| `Y_after_AP_replay_recipient_different__cf_changed` | 99.75 → 100.00 | 100.00 → 100.00 | — → — |
| `Y_after_AP_replay_recipient_different__cf_unchanged` | — → — | 99.33 → 100.00 | 98.25 → 98.00 |
| `Joint_AP_Y_after_AP_replay_recipient_different__cf_changed` | 99.75 → 100.00 | 100.00 → 100.00 | — → — |
| `Joint_AP_Y_after_AP_replay_recipient_different__cf_unchanged` | — → — | 99.33 → 100.00 | 98.25 → 98.00 |
| `Y_after_AP_replay_recipient_same__cf_changed` | 92.00 → 98.50 | 90.04 → 98.80 | — → — |
| `Y_after_AP_replay_recipient_same__cf_unchanged` | — → — | 97.99 → 100.00 | 86.00 → 81.00 |
| `Joint_AP_Y_after_AP_replay_recipient_same__cf_changed` | 92.00 → 98.50 | 90.04 → 98.80 | — → — |
| `Joint_AP_Y_after_AP_replay_recipient_same__cf_unchanged` | — → — | 97.99 → 100.00 | 86.00 → 81.00 |
| `Y_via_AT_replay__cf_changed` | 98.25 → 99.75 | 98.41 → 99.60 | — → — |
| `Y_via_AT_replay__cf_unchanged` | — → — | 100.00 → 98.66 | 99.25 → 99.25 |
| `Y_restored_via_AT__cf_changed` | 96.00 → 94.25 | 93.63 → 94.82 | — → — |
| `Y_restored_via_AT__cf_unchanged` | — → — | 97.32 → 96.64 | 99.25 → 99.25 |
| `Joint_AT_Y_after_O1__cf_changed` | 97.00 → 99.25 | 95.62 → 97.21 | — → — |
| `Joint_AT_Y_after_O1__cf_unchanged` | — → — | 99.33 → 97.99 | 96.50 → 96.50 |
| `Joint_AT_Y_via_AT_replay__cf_changed` | 96.75 → 99.25 | 95.22 → 97.61 | — → — |
| `Joint_AT_Y_via_AT_replay__cf_unchanged` | — → — | 99.33 → 97.99 | 96.50 → 96.50 |
| `Joint_AT_Y_restored_via_AT__cf_changed` | 93.00 → 93.50 | 89.24 → 92.03 | — → — |
| `Joint_AT_Y_restored_via_AT__cf_unchanged` | — → — | 96.64 → 95.30 | 96.50 → 96.50 |
| `Y_restored_via_AT__mediator_changed` | 96.00 → 94.25 | 93.63 → 94.82 | — → — |
| `Y_restored_via_AT__direct_correct` | 95.93 → 94.24 | 94.97 → 95.45 | 100.00 → 100.00 |
| `Y_after_AT_replay_recipient_different__cf_changed` | 97.75 → 99.00 | 98.41 → 99.20 | — → — |
| `Y_after_AT_replay_recipient_different__cf_unchanged` | — → — | 100.00 → 98.66 | 96.25 → 96.25 |
| `Joint_AT_Y_after_AT_replay_recipient_different__cf_changed` | 96.25 → 98.50 | 95.22 → 97.61 | — → — |
| `Joint_AT_Y_after_AT_replay_recipient_different__cf_unchanged` | — → — | 99.33 → 97.99 | 94.75 → 94.75 |
| `Y_after_AT_replay_recipient_same__cf_changed` | 98.25 → 99.25 | 98.01 → 99.20 | — → — |
| `Y_after_AT_replay_recipient_same__cf_unchanged` | — → — | 100.00 → 98.66 | 96.75 → 96.75 |
| `Joint_AT_Y_after_AT_replay_recipient_same__cf_changed` | 96.25 → 98.75 | 95.62 → 97.61 | — → — |
| `Joint_AT_Y_after_AT_replay_recipient_same__cf_unchanged` | — → — | 99.33 → 97.99 | 95.25 → 95.25 |
| `Joint_O1_Q_AP_AT_Y_after_O1__cf_changed` | 83.75 → 99.00 | 80.48 → 96.02 | — → — |
| `Joint_O1_Q_AP_AT_Y_after_O1__cf_unchanged` | — → — | 99.33 → 97.32 | 96.00 → 96.50 |
| `joint__cf_changed` | 83.75 → 99.00 | 80.48 → 96.02 | — → — |
| `joint__cf_unchanged` | — → — | 99.33 → 97.32 | 96.00 → 96.50 |

</details>

### O2 intervention

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_O2` | 98.75 → 99.00 | 99.50 → 99.25 | 99.00 → 98.75 |
| `direct_iia` | 98.75 → 99.00 | 99.50 → 99.25 | 99.00 → 98.75 |
| `clean_base_acc` | 99.25 → 99.25 | 99.50 → 99.50 | 99.00 → 99.00 |
| `clean_source_acc` | 99.75 → 99.75 | 99.75 → 99.75 | 100.00 → 100.00 |
| `Y_raw_after_O2` | 98.75 → 99.00 | 99.50 → 99.25 | 99.00 → 99.25 |
| `O2_clean_base` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O2_clean_base_anchor` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O2_clean_base_partner` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O2_clean_source` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O2_clean_source_anchor` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O2_clean_source_partner` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O2_after_O2` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O2_after_O2_anchor` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O2_after_O2_partner` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `Q_clean_base` | 99.50 → 99.25 | 99.25 → 99.25 | 99.50 → 99.75 |
| `Q_clean_source` | 99.75 → 99.75 | 100.00 → 100.00 | 98.50 → 99.25 |
| `Q_after_O2` | 76.75 → 99.50 | 85.00 → 99.75 | 99.50 → 99.75 |
| `AP_clean_base` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `AP_clean_source` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 99.75 |
| `AP_after_O2` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `AT_clean_base` | 97.50 → 97.50 | 97.25 → 97.25 | 98.00 → 98.00 |
| `AT_clean_source` | 99.00 → 99.00 | 99.25 → 99.25 | 98.25 → 98.25 |
| `AT_after_O2` | 97.75 → 98.50 | 99.00 → 99.25 | 98.25 → 98.25 |
| `Y_via_Q_replay` | 31.75 → 95.00 | 51.50 → 96.50 | 99.25 → 99.00 |
| `Y_restored_via_Q` | 58.50 → 84.75 | 70.75 → 86.50 | 99.25 → 98.50 |
| `Joint_Q_Y_after_O2` | 76.00 → 98.50 | 84.50 → 99.00 | 98.50 → 98.50 |
| `Joint_Q_Y_via_Q_replay` | 28.00 → 94.75 | 48.50 → 96.25 | 98.75 → 98.75 |
| `Joint_Q_Y_restored_via_Q` | 44.25 → 83.25 | 62.00 → 86.00 | 98.50 → 98.25 |
| `Y_after_Q_replay_recipient_different` | 57.75 → 92.75 | 65.25 → 95.50 | 86.00 → 87.25 |
| `Joint_Q_Y_after_Q_replay_recipient_different` | 47.50 → 92.25 | 59.00 → 95.25 | 85.75 → 87.25 |
| `Y_after_Q_replay_recipient_same` | 85.25 → 99.50 | 90.75 → 98.75 | 94.75 → 96.25 |
| `Joint_Q_Y_after_Q_replay_recipient_same` | 68.00 → 99.00 | 78.50 → 98.50 | 94.25 → 96.00 |
| `Y_via_AP_replay` | 99.25 → 100.00 | 99.75 → 99.50 | 99.25 → 99.25 |
| `Y_restored_via_AP` | 99.25 → 99.75 | 98.50 → 97.00 | 99.25 → 98.75 |
| `Joint_AP_Y_after_O2` | 98.75 → 99.00 | 99.50 → 99.25 | 99.00 → 98.75 |
| `Joint_AP_Y_via_AP_replay` | 99.25 → 100.00 | 99.75 → 99.50 | 99.25 → 99.25 |
| `Joint_AP_Y_restored_via_AP` | 98.00 → 98.75 | 98.25 → 96.50 | 99.00 → 98.75 |
| `Y_after_AP_replay_recipient_different` | 99.50 → 99.75 | 99.25 → 100.00 | 98.00 → 98.75 |
| `Joint_AP_Y_after_AP_replay_recipient_different` | 99.50 → 99.75 | 99.25 → 100.00 | 98.00 → 98.75 |
| `Y_after_AP_replay_recipient_same` | 93.00 → 99.75 | 93.50 → 96.50 | 85.50 → 84.50 |
| `Joint_AP_Y_after_AP_replay_recipient_same` | 93.00 → 99.75 | 93.50 → 96.50 | 85.50 → 84.50 |
| `Y_via_AT_replay` | 98.75 → 99.25 | 99.75 → 99.00 | 99.25 → 99.00 |
| `Y_restored_via_AT` | 95.50 → 94.25 | 93.50 → 93.50 | 99.25 → 99.00 |
| `Joint_AT_Y_after_O2` | 97.50 → 98.00 | 98.75 → 99.00 | 97.50 → 97.25 |
| `Joint_AT_Y_via_AT_replay` | 97.25 → 98.00 | 99.00 → 98.75 | 97.75 → 97.50 |
| `Joint_AT_Y_restored_via_AT` | 93.00 → 92.25 | 92.75 → 92.75 | 97.50 → 97.00 |
| `Y_after_AT_replay_recipient_different` | 98.50 → 98.00 | 99.25 → 99.25 | 96.75 → 96.75 |
| `Joint_AT_Y_after_AT_replay_recipient_different` | 97.00 → 97.00 | 98.75 → 99.00 | 95.50 → 95.50 |
| `Y_after_AT_replay_recipient_same` | 98.75 → 99.25 | 99.75 → 99.00 | 97.75 → 97.75 |
| `Joint_AT_Y_after_AT_replay_recipient_same` | 97.25 → 98.00 | 99.00 → 98.75 | 96.50 → 96.50 |
| `Joint_O2_Q_AP_AT_Y_after_O2` | 75.00 → 97.50 | 84.00 → 98.75 | 97.00 → 97.00 |
| `joint` | 75.00 → 97.50 | 84.00 → 98.75 | 97.00 → 97.00 |

<details>
<summary>Subset and conditional metrics</summary>

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_O2__cf_changed` | 98.75 → 99.00 | 99.64 → 99.28 | — → — |
| `Y_after_O2__cf_unchanged` | — → — | 99.18 → 99.18 | 99.00 → 98.75 |
| `direct_iia__cf_changed` | 98.75 → 99.00 | 99.64 → 99.28 | — → — |
| `direct_iia__cf_unchanged` | — → — | 99.18 → 99.18 | 99.00 → 98.75 |
| `Y_raw_after_O2__cf_changed` | 98.75 → 99.00 | 99.64 → 99.28 | — → — |
| `Y_raw_after_O2__cf_unchanged` | — → — | 99.18 → 99.18 | 99.00 → 99.25 |
| `O2_after_O2__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O2_after_O2__cf_unchanged` | — → — | 100.00 → 100.00 | 100.00 → 100.00 |
| `O2_after_O2_anchor__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O2_after_O2_anchor__cf_unchanged` | — → — | 100.00 → 100.00 | 100.00 → 100.00 |
| `O2_after_O2_partner__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O2_after_O2_partner__cf_unchanged` | — → — | 100.00 → 100.00 | — → — |
| `Q_after_O2__cf_changed` | 76.75 → 99.50 | 78.42 → 99.64 | — → — |
| `Q_after_O2__cf_unchanged` | — → — | 100.00 → 100.00 | 99.50 → 99.75 |
| `AP_after_O2__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `AP_after_O2__cf_unchanged` | — → — | 100.00 → 100.00 | 100.00 → 100.00 |
| `AT_after_O2__cf_changed` | 97.75 → 98.50 | 98.92 → 99.28 | — → — |
| `AT_after_O2__cf_unchanged` | — → — | 99.18 → 99.18 | 98.25 → 98.25 |
| `Y_via_Q_replay__cf_changed` | 31.75 → 95.00 | 30.94 → 94.96 | — → — |
| `Y_via_Q_replay__cf_unchanged` | — → — | 98.36 → 100.00 | 99.25 → 99.00 |
| `Y_restored_via_Q__cf_changed` | 58.50 → 84.75 | 58.27 → 80.94 | — → — |
| `Y_restored_via_Q__cf_unchanged` | — → — | 99.18 → 99.18 | 99.25 → 98.50 |
| `Joint_Q_Y_after_O2__cf_changed` | 76.00 → 98.50 | 78.06 → 98.92 | — → — |
| `Joint_Q_Y_after_O2__cf_unchanged` | — → — | 99.18 → 99.18 | 98.50 → 98.50 |
| `Joint_Q_Y_via_Q_replay__cf_changed` | 28.00 → 94.75 | 26.62 → 94.60 | — → — |
| `Joint_Q_Y_via_Q_replay__cf_unchanged` | — → — | 98.36 → 100.00 | 98.75 → 98.75 |
| `Joint_Q_Y_restored_via_Q__cf_changed` | 44.25 → 83.25 | 45.68 → 80.22 | — → — |
| `Joint_Q_Y_restored_via_Q__cf_unchanged` | — → — | 99.18 → 99.18 | 98.50 → 98.25 |
| `Y_restored_via_Q__mediator_changed` | 58.50 → 84.75 | 58.27 → 80.94 | — → — |
| `Y_restored_via_Q__direct_correct` | 58.48 → 84.60 | 71.11 → 86.90 | 100.00 → 99.75 |
| `Y_after_Q_replay_recipient_different__cf_changed` | 57.75 → 92.75 | 54.32 → 94.60 | — → — |
| `Y_after_Q_replay_recipient_different__cf_unchanged` | — → — | 90.16 → 97.54 | 86.00 → 87.25 |
| `Joint_Q_Y_after_Q_replay_recipient_different__cf_changed` | 47.50 → 92.25 | 45.32 → 94.24 | — → — |
| `Joint_Q_Y_after_Q_replay_recipient_different__cf_unchanged` | — → — | 90.16 → 97.54 | 85.75 → 87.25 |
| `Y_after_Q_replay_recipient_same__cf_changed` | 85.25 → 99.50 | 87.41 → 98.56 | — → — |
| `Y_after_Q_replay_recipient_same__cf_unchanged` | — → — | 98.36 → 99.18 | 94.75 → 96.25 |
| `Joint_Q_Y_after_Q_replay_recipient_same__cf_changed` | 68.00 → 99.00 | 69.78 → 98.20 | — → — |
| `Joint_Q_Y_after_Q_replay_recipient_same__cf_unchanged` | — → — | 98.36 → 99.18 | 94.25 → 96.00 |
| `Y_via_AP_replay__cf_changed` | 99.25 → 100.00 | 99.64 → 100.00 | — → — |
| `Y_via_AP_replay__cf_unchanged` | — → — | 100.00 → 98.36 | 99.25 → 99.25 |
| `Y_restored_via_AP__cf_changed` | 99.25 → 99.75 | 98.92 → 99.28 | — → — |
| `Y_restored_via_AP__cf_unchanged` | — → — | 97.54 → 91.80 | 99.25 → 98.75 |
| `Joint_AP_Y_after_O2__cf_changed` | 98.75 → 99.00 | 99.64 → 99.28 | — → — |
| `Joint_AP_Y_after_O2__cf_unchanged` | — → — | 99.18 → 99.18 | 99.00 → 98.75 |
| `Joint_AP_Y_via_AP_replay__cf_changed` | 99.25 → 100.00 | 99.64 → 100.00 | — → — |
| `Joint_AP_Y_via_AP_replay__cf_unchanged` | — → — | 100.00 → 98.36 | 99.25 → 99.25 |
| `Joint_AP_Y_restored_via_AP__cf_changed` | 98.00 → 98.75 | 98.56 → 98.56 | — → — |
| `Joint_AP_Y_restored_via_AP__cf_unchanged` | — → — | 97.54 → 91.80 | 99.00 → 98.75 |
| `Y_restored_via_AP__mediator_changed` | 99.25 → 99.75 | 98.92 → 99.28 | — → — |
| `Y_restored_via_AP__direct_correct` | 99.24 → 99.75 | 98.74 → 97.23 | 100.00 → 100.00 |
| `Y_after_AP_replay_recipient_different__cf_changed` | 99.50 → 99.75 | 100.00 → 100.00 | — → — |
| `Y_after_AP_replay_recipient_different__cf_unchanged` | — → — | 97.54 → 100.00 | 98.00 → 98.75 |
| `Joint_AP_Y_after_AP_replay_recipient_different__cf_changed` | 99.50 → 99.75 | 100.00 → 100.00 | — → — |
| `Joint_AP_Y_after_AP_replay_recipient_different__cf_unchanged` | — → — | 97.54 → 100.00 | 98.00 → 98.75 |
| `Y_after_AP_replay_recipient_same__cf_changed` | 93.00 → 99.75 | 93.53 → 97.48 | — → — |
| `Y_after_AP_replay_recipient_same__cf_unchanged` | — → — | 93.44 → 94.26 | 85.50 → 84.50 |
| `Joint_AP_Y_after_AP_replay_recipient_same__cf_changed` | 93.00 → 99.75 | 93.53 → 97.48 | — → — |
| `Joint_AP_Y_after_AP_replay_recipient_same__cf_unchanged` | — → — | 93.44 → 94.26 | 85.50 → 84.50 |
| `Y_via_AT_replay__cf_changed` | 98.75 → 99.25 | 99.64 → 98.92 | — → — |
| `Y_via_AT_replay__cf_unchanged` | — → — | 100.00 → 99.18 | 99.25 → 99.00 |
| `Y_restored_via_AT__cf_changed` | 95.50 → 94.25 | 92.45 → 91.37 | — → — |
| `Y_restored_via_AT__cf_unchanged` | — → — | 95.90 → 98.36 | 99.25 → 99.00 |
| `Joint_AT_Y_after_O2__cf_changed` | 97.50 → 98.00 | 98.92 → 98.92 | — → — |
| `Joint_AT_Y_after_O2__cf_unchanged` | — → — | 98.36 → 99.18 | 97.50 → 97.25 |
| `Joint_AT_Y_via_AT_replay__cf_changed` | 97.25 → 98.00 | 98.92 → 98.56 | — → — |
| `Joint_AT_Y_via_AT_replay__cf_unchanged` | — → — | 99.18 → 99.18 | 97.75 → 97.50 |
| `Joint_AT_Y_restored_via_AT__cf_changed` | 93.00 → 92.25 | 91.73 → 90.29 | — → — |
| `Joint_AT_Y_restored_via_AT__cf_unchanged` | — → — | 95.08 → 98.36 | 97.50 → 97.00 |
| `Y_restored_via_AT__mediator_changed` | 95.50 → 94.25 | 92.45 → 91.37 | — → — |
| `Y_restored_via_AT__direct_correct` | 95.44 → 94.19 | 93.72 → 93.70 | 100.00 → 99.75 |
| `Y_after_AT_replay_recipient_different__cf_changed` | 98.50 → 98.00 | 98.92 → 99.28 | — → — |
| `Y_after_AT_replay_recipient_different__cf_unchanged` | — → — | 100.00 → 99.18 | 96.75 → 96.75 |
| `Joint_AT_Y_after_AT_replay_recipient_different__cf_changed` | 97.00 → 97.00 | 98.56 → 98.92 | — → — |
| `Joint_AT_Y_after_AT_replay_recipient_different__cf_unchanged` | — → — | 99.18 → 99.18 | 95.50 → 95.50 |
| `Y_after_AT_replay_recipient_same__cf_changed` | 98.75 → 99.25 | 100.00 → 98.92 | — → — |
| `Y_after_AT_replay_recipient_same__cf_unchanged` | — → — | 99.18 → 99.18 | 97.75 → 97.75 |
| `Joint_AT_Y_after_AT_replay_recipient_same__cf_changed` | 97.25 → 98.00 | 98.92 → 98.56 | — → — |
| `Joint_AT_Y_after_AT_replay_recipient_same__cf_unchanged` | — → — | 99.18 → 99.18 | 96.50 → 96.50 |
| `Joint_O2_Q_AP_AT_Y_after_O2__cf_changed` | 75.00 → 97.50 | 77.70 → 98.56 | — → — |
| `Joint_O2_Q_AP_AT_Y_after_O2__cf_unchanged` | — → — | 98.36 → 99.18 | 97.00 → 97.00 |
| `joint__cf_changed` | 75.00 → 97.50 | 77.70 → 98.56 | — → — |
| `joint__cf_unchanged` | — → — | 98.36 → 99.18 | 97.00 → 97.00 |

</details>

### O3 intervention

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_O3` | 98.00 → 98.75 | 98.50 → 98.00 | 99.50 → 99.25 |
| `direct_iia` | 98.00 → 98.75 | 98.50 → 98.00 | 99.50 → 99.25 |
| `clean_base_acc` | 99.50 → 99.50 | 99.75 → 99.75 | 99.25 → 99.25 |
| `clean_source_acc` | 99.50 → 99.50 | 99.75 → 99.75 | 99.75 → 99.75 |
| `Y_raw_after_O3` | 98.50 → 98.75 | 98.50 → 98.00 | 99.75 → 99.50 |
| `O3_clean_base` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O3_clean_base_anchor` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O3_clean_base_partner` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O3_clean_source` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O3_clean_source_anchor` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O3_clean_source_partner` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O3_after_O3` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O3_after_O3_anchor` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `O3_after_O3_partner` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `Q_clean_base` | 100.00 → 100.00 | 100.00 → 100.00 | 99.00 → 99.50 |
| `Q_clean_source` | 99.75 → 99.75 | 99.50 → 99.50 | 99.25 → 99.50 |
| `Q_after_O3` | 73.00 → 100.00 | 82.75 → 98.50 | 99.00 → 99.50 |
| `AP_clean_base` | 100.00 → 99.75 | 100.00 → 100.00 | 99.75 → 100.00 |
| `AP_clean_source` | 100.00 → 100.00 | 99.75 → 100.00 | 100.00 → 100.00 |
| `AP_after_O3` | 100.00 → 100.00 | 100.00 → 100.00 | 99.75 → 100.00 |
| `AT_clean_base` | 99.50 → 99.50 | 98.25 → 98.25 | 98.50 → 98.50 |
| `AT_clean_source` | 99.50 → 99.50 | 98.00 → 98.00 | 98.75 → 98.75 |
| `AT_after_O3` | 97.00 → 99.00 | 98.00 → 97.75 | 98.50 → 98.50 |
| `Y_via_Q_replay` | 32.50 → 95.25 | 55.00 → 96.00 | 98.75 → 98.75 |
| `Y_restored_via_Q` | 65.50 → 86.25 | 77.50 → 86.00 | 99.50 → 99.75 |
| `Joint_Q_Y_after_O3` | 71.50 → 98.75 | 81.50 → 96.50 | 98.50 → 98.75 |
| `Joint_Q_Y_via_Q_replay` | 29.00 → 95.25 | 52.25 → 95.25 | 97.75 → 98.25 |
| `Joint_Q_Y_restored_via_Q` | 47.50 → 85.00 | 63.50 → 83.25 | 98.25 → 98.75 |
| `Y_after_Q_replay_recipient_different` | 49.00 → 94.50 | 62.00 → 92.75 | 88.25 → 88.75 |
| `Joint_Q_Y_after_Q_replay_recipient_different` | 41.50 → 94.50 | 56.50 → 91.75 | 88.00 → 88.50 |
| `Y_after_Q_replay_recipient_same` | 75.75 → 99.50 | 79.25 → 97.25 | 96.25 → 96.25 |
| `Joint_Q_Y_after_Q_replay_recipient_same` | 58.50 → 99.50 | 70.25 → 96.25 | 95.25 → 95.75 |
| `Y_via_AP_replay` | 99.50 → 100.00 | 99.50 → 99.75 | 99.25 → 99.25 |
| `Y_restored_via_AP` | 99.50 → 99.25 | 99.00 → 95.00 | 99.00 → 99.50 |
| `Joint_AP_Y_after_O3` | 98.00 → 98.75 | 98.50 → 98.00 | 99.25 → 99.25 |
| `Joint_AP_Y_via_AP_replay` | 99.50 → 100.00 | 99.50 → 99.75 | 99.00 → 99.25 |
| `Joint_AP_Y_restored_via_AP` | 97.50 → 98.00 | 97.50 → 93.50 | 98.75 → 99.25 |
| `Y_after_AP_replay_recipient_different` | 99.25 → 99.75 | 98.50 → 100.00 | 98.75 → 98.75 |
| `Joint_AP_Y_after_AP_replay_recipient_different` | 99.25 → 99.75 | 98.50 → 100.00 | 98.50 → 98.75 |
| `Y_after_AP_replay_recipient_same` | 93.00 → 98.75 | 94.25 → 96.50 | 85.25 → 82.50 |
| `Joint_AP_Y_after_AP_replay_recipient_same` | 93.00 → 98.75 | 94.25 → 96.50 | 85.25 → 82.50 |
| `Y_via_AT_replay` | 98.00 → 99.00 | 98.50 → 98.00 | 99.75 → 99.75 |
| `Y_restored_via_AT` | 97.00 → 93.00 | 95.75 → 93.50 | 99.25 → 99.50 |
| `Joint_AT_Y_after_O3` | 96.50 → 98.50 | 97.25 → 97.25 | 98.25 → 98.00 |
| `Joint_AT_Y_via_AT_replay` | 96.75 → 98.75 | 97.50 → 97.50 | 98.25 → 98.25 |
| `Joint_AT_Y_restored_via_AT` | 93.75 → 91.50 | 93.00 → 91.00 | 97.75 → 97.50 |
| `Y_after_AT_replay_recipient_different` | 98.75 → 98.50 | 98.00 → 97.00 | 96.75 → 96.75 |
| `Joint_AT_Y_after_AT_replay_recipient_different` | 97.00 → 98.00 | 97.00 → 96.25 | 95.50 → 95.50 |
| `Y_after_AT_replay_recipient_same` | 98.25 → 98.50 | 98.00 → 97.25 | 96.75 → 96.75 |
| `Joint_AT_Y_after_AT_replay_recipient_same` | 96.50 → 98.00 | 97.25 → 96.75 | 95.50 → 95.50 |
| `Joint_O3_Q_AP_AT_Y_after_O3` | 70.25 → 98.50 | 80.75 → 95.75 | 97.00 → 97.50 |
| `joint` | 70.25 → 98.50 | 80.75 → 95.75 | 97.00 → 97.50 |

<details>
<summary>Subset and conditional metrics</summary>

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_O3__cf_changed` | 98.00 → 98.75 | 97.73 → 97.73 | — → — |
| `Y_after_O3__cf_unchanged` | — → — | 100.00 → 98.53 | 99.50 → 99.25 |
| `direct_iia__cf_changed` | 98.00 → 98.75 | 97.73 → 97.73 | — → — |
| `direct_iia__cf_unchanged` | — → — | 100.00 → 98.53 | 99.50 → 99.25 |
| `Y_raw_after_O3__cf_changed` | 98.50 → 98.75 | 97.73 → 97.73 | — → — |
| `Y_raw_after_O3__cf_unchanged` | — → — | 100.00 → 98.53 | 99.75 → 99.50 |
| `O3_after_O3__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O3_after_O3__cf_unchanged` | — → — | 100.00 → 100.00 | 100.00 → 100.00 |
| `O3_after_O3_anchor__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O3_after_O3_anchor__cf_unchanged` | — → — | 100.00 → 100.00 | 100.00 → 100.00 |
| `O3_after_O3_partner__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `O3_after_O3_partner__cf_unchanged` | — → — | 100.00 → 100.00 | — → — |
| `Q_after_O3__cf_changed` | 73.00 → 100.00 | 73.86 → 98.11 | — → — |
| `Q_after_O3__cf_unchanged` | — → — | 100.00 → 99.26 | 99.00 → 99.50 |
| `AP_after_O3__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `AP_after_O3__cf_unchanged` | — → — | 100.00 → 100.00 | 99.75 → 100.00 |
| `AT_after_O3__cf_changed` | 97.00 → 99.00 | 97.35 → 98.11 | — → — |
| `AT_after_O3__cf_unchanged` | — → — | 99.26 → 97.06 | 98.50 → 98.50 |
| `Y_via_Q_replay__cf_changed` | 32.50 → 95.25 | 32.20 → 94.32 | — → — |
| `Y_via_Q_replay__cf_unchanged` | — → — | 99.26 → 99.26 | 98.75 → 98.75 |
| `Y_restored_via_Q__cf_changed` | 65.50 → 86.25 | 65.91 → 80.30 | — → — |
| `Y_restored_via_Q__cf_unchanged` | — → — | 100.00 → 97.06 | 99.50 → 99.75 |
| `Joint_Q_Y_after_O3__cf_changed` | 71.50 → 98.75 | 71.97 → 95.83 | — → — |
| `Joint_Q_Y_after_O3__cf_unchanged` | — → — | 100.00 → 97.79 | 98.50 → 98.75 |
| `Joint_Q_Y_via_Q_replay__cf_changed` | 29.00 → 95.25 | 28.03 → 93.56 | — → — |
| `Joint_Q_Y_via_Q_replay__cf_unchanged` | — → — | 99.26 → 98.53 | 97.75 → 98.25 |
| `Joint_Q_Y_restored_via_Q__cf_changed` | 47.50 → 85.00 | 44.70 → 76.52 | — → — |
| `Joint_Q_Y_restored_via_Q__cf_unchanged` | — → — | 100.00 → 96.32 | 98.25 → 98.75 |
| `Y_restored_via_Q__mediator_changed` | 65.50 → 86.25 | 65.91 → 80.30 | — → — |
| `Y_restored_via_Q__direct_correct` | 65.31 → 86.08 | 77.66 → 86.22 | 99.75 → 100.00 |
| `Y_after_Q_replay_recipient_different__cf_changed` | 49.00 → 94.50 | 49.24 → 92.05 | — → — |
| `Y_after_Q_replay_recipient_different__cf_unchanged` | — → — | 86.76 → 94.12 | 88.25 → 88.75 |
| `Joint_Q_Y_after_Q_replay_recipient_different__cf_changed` | 41.50 → 94.50 | 40.91 → 90.91 | — → — |
| `Joint_Q_Y_after_Q_replay_recipient_different__cf_unchanged` | — → — | 86.76 → 93.38 | 88.00 → 88.50 |
| `Y_after_Q_replay_recipient_same__cf_changed` | 75.75 → 99.50 | 70.08 → 95.83 | — → — |
| `Y_after_Q_replay_recipient_same__cf_unchanged` | — → — | 97.06 → 100.00 | 96.25 → 96.25 |
| `Joint_Q_Y_after_Q_replay_recipient_same__cf_changed` | 58.50 → 99.50 | 56.44 → 94.70 | — → — |
| `Joint_Q_Y_after_Q_replay_recipient_same__cf_unchanged` | — → — | 97.06 → 99.26 | 95.25 → 95.75 |
| `Y_via_AP_replay__cf_changed` | 99.50 → 100.00 | 100.00 → 100.00 | — → — |
| `Y_via_AP_replay__cf_unchanged` | — → — | 98.53 → 99.26 | 99.25 → 99.25 |
| `Y_restored_via_AP__cf_changed` | 99.50 → 99.25 | 99.24 → 99.24 | — → — |
| `Y_restored_via_AP__cf_unchanged` | — → — | 98.53 → 86.76 | 99.00 → 99.50 |
| `Joint_AP_Y_after_O3__cf_changed` | 98.00 → 98.75 | 97.73 → 97.73 | — → — |
| `Joint_AP_Y_after_O3__cf_unchanged` | — → — | 100.00 → 98.53 | 99.25 → 99.25 |
| `Joint_AP_Y_via_AP_replay__cf_changed` | 99.50 → 100.00 | 100.00 → 100.00 | — → — |
| `Joint_AP_Y_via_AP_replay__cf_unchanged` | — → — | 98.53 → 99.26 | 99.00 → 99.25 |
| `Joint_AP_Y_restored_via_AP__cf_changed` | 97.50 → 98.00 | 96.97 → 96.97 | — → — |
| `Joint_AP_Y_restored_via_AP__cf_unchanged` | — → — | 98.53 → 86.76 | 98.75 → 99.25 |
| `Y_restored_via_AP__mediator_changed` | 99.50 → 99.25 | 99.24 → 99.24 | — → — |
| `Y_restored_via_AP__direct_correct` | 99.49 → 99.24 | 98.98 → 95.41 | 99.50 → 100.00 |
| `Y_after_AP_replay_recipient_different__cf_changed` | 99.25 → 99.75 | 98.86 → 100.00 | — → — |
| `Y_after_AP_replay_recipient_different__cf_unchanged` | — → — | 97.79 → 100.00 | 98.75 → 98.75 |
| `Joint_AP_Y_after_AP_replay_recipient_different__cf_changed` | 99.25 → 99.75 | 98.86 → 100.00 | — → — |
| `Joint_AP_Y_after_AP_replay_recipient_different__cf_unchanged` | — → — | 97.79 → 100.00 | 98.50 → 98.75 |
| `Y_after_AP_replay_recipient_same__cf_changed` | 93.00 → 98.75 | 93.94 → 98.11 | — → — |
| `Y_after_AP_replay_recipient_same__cf_unchanged` | — → — | 94.85 → 93.38 | 85.25 → 82.50 |
| `Joint_AP_Y_after_AP_replay_recipient_same__cf_changed` | 93.00 → 98.75 | 93.94 → 98.11 | — → — |
| `Joint_AP_Y_after_AP_replay_recipient_same__cf_unchanged` | — → — | 94.85 → 93.38 | 85.25 → 82.50 |
| `Y_via_AT_replay__cf_changed` | 98.00 → 99.00 | 97.73 → 98.11 | — → — |
| `Y_via_AT_replay__cf_unchanged` | — → — | 100.00 → 97.79 | 99.75 → 99.75 |
| `Y_restored_via_AT__cf_changed` | 97.00 → 93.00 | 95.83 → 92.05 | — → — |
| `Y_restored_via_AT__cf_unchanged` | — → — | 95.59 → 96.32 | 99.25 → 99.50 |
| `Joint_AT_Y_after_O3__cf_changed` | 96.50 → 98.50 | 96.21 → 97.35 | — → — |
| `Joint_AT_Y_after_O3__cf_unchanged` | — → — | 99.26 → 97.06 | 98.25 → 98.00 |
| `Joint_AT_Y_via_AT_replay__cf_changed` | 96.75 → 98.75 | 96.59 → 97.73 | — → — |
| `Joint_AT_Y_via_AT_replay__cf_unchanged` | — → — | 99.26 → 97.06 | 98.25 → 98.25 |
| `Joint_AT_Y_restored_via_AT__cf_changed` | 93.75 → 91.50 | 92.05 → 89.77 | — → — |
| `Joint_AT_Y_restored_via_AT__cf_unchanged` | — → — | 94.85 → 93.38 | 97.75 → 97.50 |
| `Y_restored_via_AT__mediator_changed` | 97.00 → 93.00 | 95.83 → 92.05 | — → — |
| `Y_restored_via_AT__direct_correct` | 97.19 → 92.91 | 95.69 → 93.62 | 99.50 → 99.50 |
| `Y_after_AT_replay_recipient_different__cf_changed` | 98.75 → 98.50 | 96.97 → 96.59 | — → — |
| `Y_after_AT_replay_recipient_different__cf_unchanged` | — → — | 100.00 → 97.79 | 96.75 → 96.75 |
| `Joint_AT_Y_after_AT_replay_recipient_different__cf_changed` | 97.00 → 98.00 | 95.83 → 96.21 | — → — |
| `Joint_AT_Y_after_AT_replay_recipient_different__cf_unchanged` | — → — | 99.26 → 96.32 | 95.50 → 95.50 |
| `Y_after_AT_replay_recipient_same__cf_changed` | 98.25 → 98.50 | 97.35 → 97.35 | — → — |
| `Y_after_AT_replay_recipient_same__cf_unchanged` | — → — | 99.26 → 97.06 | 96.75 → 96.75 |
| `Joint_AT_Y_after_AT_replay_recipient_same__cf_changed` | 96.50 → 98.00 | 96.21 → 96.97 | — → — |
| `Joint_AT_Y_after_AT_replay_recipient_same__cf_unchanged` | — → — | 99.26 → 96.32 | 95.50 → 95.50 |
| `Joint_O3_Q_AP_AT_Y_after_O3__cf_changed` | 70.25 → 98.50 | 71.21 → 95.45 | — → — |
| `Joint_O3_Q_AP_AT_Y_after_O3__cf_unchanged` | — → — | 99.26 → 96.32 | 97.00 → 97.50 |
| `joint__cf_changed` | 70.25 → 98.50 | 71.21 → 95.45 | — → — |
| `joint__cf_unchanged` | — → — | 99.26 → 96.32 | 97.00 → 97.50 |

</details>

### Q intervention

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_Q` | 86.25 → 87.75 | 89.00 → 90.75 | 96.50 → 96.75 |
| `direct_iia` | 86.25 → 87.75 | 89.00 → 90.75 | 96.50 → 96.75 |
| `clean_base_acc` | 99.75 → 99.75 | 99.75 → 99.75 | 99.50 → 99.50 |
| `clean_source_acc` | 100.00 → 100.00 | 99.75 → 99.75 | 99.75 → 99.75 |
| `Y_raw_after_Q` | 86.75 → 87.25 | 89.75 → 91.25 | 96.50 → 96.50 |
| `Q_clean_base` | 99.75 → 99.75 | 99.75 → 99.75 | 99.75 → 100.00 |
| `Q_clean_source` | 99.75 → 99.75 | 100.00 → 100.00 | 99.75 → 100.00 |
| `Q_after_Q` | 99.75 → 99.75 | 100.00 → 100.00 | 99.75 → 100.00 |
| `AP_clean_base` | 100.00 → 100.00 | 100.00 → 100.00 | 99.75 → 100.00 |
| `AP_clean_source` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `AP_after_Q` | 94.25 → 95.50 | 96.50 → 97.25 | 99.25 → 100.00 |
| `AT_clean_base` | 98.00 → 98.00 | 98.75 → 98.75 | 98.75 → 98.75 |
| `AT_clean_source` | 98.25 → 98.25 | 99.00 → 99.00 | 98.75 → 98.75 |
| `AT_after_Q` | 90.50 → 92.50 | 90.50 → 92.00 | 96.75 → 97.25 |
| `Y_via_AP_replay` | 94.00 → 96.00 | 96.00 → 97.00 | 93.50 → 92.00 |
| `Y_restored_via_AP` | 99.75 → 100.00 | 99.00 → 99.75 | 99.25 → 99.25 |
| `Joint_AP_Y_after_Q` | 84.25 → 86.25 | 87.75 → 90.00 | 95.75 → 96.75 |
| `Joint_AP_Y_via_AP_replay` | 90.50 → 93.00 | 93.75 → 95.75 | 93.00 → 92.00 |
| `Joint_AP_Y_restored_via_AP` | 84.25 → 86.25 | 86.75 → 89.75 | 95.50 → 96.50 |
| `Y_after_AP_replay_recipient_different` | 92.00 → 94.50 | 94.25 → 94.75 | 97.25 → 97.00 |
| `Joint_AP_Y_after_AP_replay_recipient_different` | 88.50 → 91.75 | 92.00 → 93.50 | 96.75 → 97.00 |
| `Y_after_AP_replay_recipient_same` | 70.25 → 72.50 | 72.75 → 75.25 | 81.00 → 75.75 |
| `Joint_AP_Y_after_AP_replay_recipient_same` | 69.25 → 71.25 | 72.25 → 74.75 | 80.75 → 75.75 |
| `Y_via_AT_replay` | 89.25 → 90.25 | 91.50 → 92.00 | 96.50 → 96.50 |
| `Y_restored_via_AT` | 99.50 → 99.50 | 97.75 → 98.00 | 100.00 → 99.75 |
| `Joint_AT_Y_after_Q` | 85.00 → 86.00 | 86.00 → 89.00 | 94.75 → 95.00 |
| `Joint_AT_Y_via_AT_replay` | 87.25 → 88.25 | 87.75 → 89.50 | 94.75 → 94.75 |
| `Joint_AT_Y_restored_via_AT` | 84.50 → 85.50 | 84.00 → 87.00 | 94.75 → 95.00 |
| `Y_after_AT_replay_recipient_different` | 87.50 → 88.25 | 89.25 → 90.50 | 95.75 → 95.25 |
| `Joint_AT_Y_after_AT_replay_recipient_different` | 85.75 → 86.25 | 87.25 → 89.00 | 94.00 → 94.25 |
| `Y_after_AT_replay_recipient_same` | 88.25 → 89.25 | 88.00 → 91.50 | 97.50 → 97.50 |
| `Joint_AT_Y_after_AT_replay_recipient_same` | 86.25 → 87.25 | 86.00 → 89.25 | 95.25 → 95.75 |
| `Joint_Q_AP_AT_Y_after_Q` | 83.25 → 84.75 | 85.00 → 88.50 | 93.75 → 95.00 |
| `joint` | 83.25 → 84.75 | 85.00 → 88.50 | 93.75 → 95.00 |

<details>
<summary>Subset and conditional metrics</summary>

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_Q__cf_changed` | 86.25 → 87.75 | 89.00 → 90.75 | — → — |
| `Y_after_Q__cf_unchanged` | — → — | — → — | 96.50 → 96.75 |
| `direct_iia__cf_changed` | 86.25 → 87.75 | 89.00 → 90.75 | — → — |
| `direct_iia__cf_unchanged` | — → — | — → — | 96.50 → 96.75 |
| `Y_raw_after_Q__cf_changed` | 86.75 → 87.25 | 89.75 → 91.25 | — → — |
| `Y_raw_after_Q__cf_unchanged` | — → — | — → — | 96.50 → 96.50 |
| `Q_after_Q__cf_changed` | 99.75 → 99.75 | 100.00 → 100.00 | — → — |
| `Q_after_Q__cf_unchanged` | — → — | — → — | 99.75 → 100.00 |
| `AP_after_Q__cf_changed` | 94.25 → 95.50 | 96.50 → 97.25 | — → — |
| `AP_after_Q__cf_unchanged` | — → — | — → — | 99.25 → 100.00 |
| `AT_after_Q__cf_changed` | 90.50 → 92.50 | 90.50 → 92.00 | — → — |
| `AT_after_Q__cf_unchanged` | — → — | — → — | 96.75 → 97.25 |
| `Y_via_AP_replay__cf_changed` | 94.00 → 96.00 | 96.00 → 97.00 | — → — |
| `Y_via_AP_replay__cf_unchanged` | — → — | — → — | 93.50 → 92.00 |
| `Y_restored_via_AP__cf_changed` | 99.75 → 100.00 | 99.00 → 99.75 | — → — |
| `Y_restored_via_AP__cf_unchanged` | — → — | — → — | 99.25 → 99.25 |
| `Joint_AP_Y_after_Q__cf_changed` | 84.25 → 86.25 | 87.75 → 90.00 | — → — |
| `Joint_AP_Y_after_Q__cf_unchanged` | — → — | — → — | 95.75 → 96.75 |
| `Joint_AP_Y_via_AP_replay__cf_changed` | 90.50 → 93.00 | 93.75 → 95.75 | — → — |
| `Joint_AP_Y_via_AP_replay__cf_unchanged` | — → — | — → — | 93.00 → 92.00 |
| `Joint_AP_Y_restored_via_AP__cf_changed` | 84.25 → 86.25 | 86.75 → 89.75 | — → — |
| `Joint_AP_Y_restored_via_AP__cf_unchanged` | — → — | — → — | 95.50 → 96.50 |
| `Y_restored_via_AP__mediator_changed` | 99.75 → 100.00 | 99.00 → 99.75 | — → — |
| `Y_restored_via_AP__direct_correct` | 100.00 → 100.00 | 98.88 → 99.72 | 99.74 → 99.74 |
| `Y_after_AP_replay_recipient_different__cf_changed` | 92.00 → 94.50 | 94.25 → 94.75 | — → — |
| `Y_after_AP_replay_recipient_different__cf_unchanged` | — → — | — → — | 97.25 → 97.00 |
| `Joint_AP_Y_after_AP_replay_recipient_different__cf_changed` | 88.50 → 91.75 | 92.00 → 93.50 | — → — |
| `Joint_AP_Y_after_AP_replay_recipient_different__cf_unchanged` | — → — | — → — | 96.75 → 97.00 |
| `Y_after_AP_replay_recipient_same__cf_changed` | 70.25 → 72.50 | 72.75 → 75.25 | — → — |
| `Y_after_AP_replay_recipient_same__cf_unchanged` | — → — | — → — | 81.00 → 75.75 |
| `Joint_AP_Y_after_AP_replay_recipient_same__cf_changed` | 69.25 → 71.25 | 72.25 → 74.75 | — → — |
| `Joint_AP_Y_after_AP_replay_recipient_same__cf_unchanged` | — → — | — → — | 80.75 → 75.75 |
| `Y_via_AT_replay__cf_changed` | 89.25 → 90.25 | 91.50 → 92.00 | — → — |
| `Y_via_AT_replay__cf_unchanged` | — → — | — → — | 96.50 → 96.50 |
| `Y_restored_via_AT__cf_changed` | 99.50 → 99.50 | 97.75 → 98.00 | — → — |
| `Y_restored_via_AT__cf_unchanged` | — → — | — → — | 100.00 → 99.75 |
| `Joint_AT_Y_after_Q__cf_changed` | 85.00 → 86.00 | 86.00 → 89.00 | — → — |
| `Joint_AT_Y_after_Q__cf_unchanged` | — → — | — → — | 94.75 → 95.00 |
| `Joint_AT_Y_via_AT_replay__cf_changed` | 87.25 → 88.25 | 87.75 → 89.50 | — → — |
| `Joint_AT_Y_via_AT_replay__cf_unchanged` | — → — | — → — | 94.75 → 94.75 |
| `Joint_AT_Y_restored_via_AT__cf_changed` | 84.50 → 85.50 | 84.00 → 87.00 | — → — |
| `Joint_AT_Y_restored_via_AT__cf_unchanged` | — → — | — → — | 94.75 → 95.00 |
| `Y_restored_via_AT__mediator_changed` | 99.50 → 99.50 | 97.75 → 98.00 | — → — |
| `Y_restored_via_AT__direct_correct` | 99.42 → 99.43 | 97.75 → 97.80 | 100.00 → 100.00 |
| `Y_after_AT_replay_recipient_different__cf_changed` | 87.50 → 88.25 | 89.25 → 90.50 | — → — |
| `Y_after_AT_replay_recipient_different__cf_unchanged` | — → — | — → — | 95.75 → 95.25 |
| `Joint_AT_Y_after_AT_replay_recipient_different__cf_changed` | 85.75 → 86.25 | 87.25 → 89.00 | — → — |
| `Joint_AT_Y_after_AT_replay_recipient_different__cf_unchanged` | — → — | — → — | 94.00 → 94.25 |
| `Y_after_AT_replay_recipient_same__cf_changed` | 88.25 → 89.25 | 88.00 → 91.50 | — → — |
| `Y_after_AT_replay_recipient_same__cf_unchanged` | — → — | — → — | 97.50 → 97.50 |
| `Joint_AT_Y_after_AT_replay_recipient_same__cf_changed` | 86.25 → 87.25 | 86.00 → 89.25 | — → — |
| `Joint_AT_Y_after_AT_replay_recipient_same__cf_unchanged` | — → — | — → — | 95.25 → 95.75 |
| `Joint_Q_AP_AT_Y_after_Q__cf_changed` | 83.25 → 84.75 | 85.00 → 88.50 | — → — |
| `Joint_Q_AP_AT_Y_after_Q__cf_unchanged` | — → — | — → — | 93.75 → 95.00 |
| `joint__cf_changed` | 83.25 → 84.75 | 85.00 → 88.50 | — → — |
| `joint__cf_unchanged` | — → — | — → — | 93.75 → 95.00 |

</details>

### AP intervention

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_AP` | 98.50 → 98.25 | 99.25 → 98.50 | 86.00 → 82.50 |
| `direct_iia` | 98.50 → 98.25 | 99.25 → 98.50 | 86.00 → 82.50 |
| `clean_base_acc` | 99.50 → 99.50 | 99.50 → 99.50 | 99.50 → 99.50 |
| `clean_source_acc` | 99.25 → 99.25 | 99.50 → 99.50 | 99.25 → 99.25 |
| `Y_raw_after_AP` | 98.50 → 98.00 | 99.25 → 98.50 | 85.75 → 81.75 |
| `AP_clean_base` | 100.00 → 100.00 | 100.00 → 100.00 | 99.75 → 100.00 |
| `AP_clean_source` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `AP_after_AP` | 100.00 → 100.00 | 100.00 → 100.00 | 100.00 → 100.00 |
| `AT_clean_base` | 97.00 → 97.00 | 98.50 → 98.50 | 97.25 → 97.25 |
| `AT_clean_source` | 99.00 → 99.00 | 98.25 → 98.25 | 98.25 → 98.25 |
| `AT_after_AP` | 98.75 → 98.00 | 99.25 → 98.25 | 86.75 → 81.00 |
| `Y_via_AT_replay` | 98.25 → 98.75 | 99.25 → 98.50 | 85.50 → 81.00 |
| `Y_restored_via_AT` | 96.50 → 96.75 | 97.00 → 96.50 | 98.50 → 97.50 |
| `Joint_AT_Y_after_AP` | 98.50 → 97.75 | 99.00 → 98.00 | 83.75 → 78.50 |
| `Joint_AT_Y_via_AT_replay` | 98.25 → 97.75 | 99.00 → 98.00 | 83.75 → 77.75 |
| `Joint_AT_Y_restored_via_AT` | 95.00 → 94.50 | 96.25 → 94.50 | 82.50 → 76.25 |
| `Y_after_AT_replay_recipient_different` | 98.50 → 98.50 | 99.25 → 98.25 | 86.25 → 81.00 |
| `Joint_AT_Y_after_AT_replay_recipient_different` | 98.25 → 97.75 | 99.00 → 98.00 | 83.25 → 78.00 |
| `Y_after_AT_replay_recipient_same` | 98.25 → 98.25 | 99.25 → 98.00 | 85.25 → 77.75 |
| `Joint_AT_Y_after_AT_replay_recipient_same` | 98.00 → 97.75 | 99.00 → 97.75 | 83.50 → 75.50 |
| `Joint_AP_AT_Y_after_AP` | 98.50 → 97.75 | 99.00 → 98.00 | 83.75 → 78.50 |
| `joint` | 98.50 → 97.75 | 99.00 → 98.00 | 83.75 → 78.50 |

<details>
<summary>Subset and conditional metrics</summary>

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_AP__cf_changed` | 98.50 → 98.25 | 99.25 → 98.50 | — → — |
| `Y_after_AP__cf_unchanged` | — → — | — → — | 86.00 → 82.50 |
| `direct_iia__cf_changed` | 98.50 → 98.25 | 99.25 → 98.50 | — → — |
| `direct_iia__cf_unchanged` | — → — | — → — | 86.00 → 82.50 |
| `Y_raw_after_AP__cf_changed` | 98.50 → 98.00 | 99.25 → 98.50 | — → — |
| `Y_raw_after_AP__cf_unchanged` | — → — | — → — | 85.75 → 81.75 |
| `AP_after_AP__cf_changed` | 100.00 → 100.00 | 100.00 → 100.00 | — → — |
| `AP_after_AP__cf_unchanged` | — → — | — → — | 100.00 → 100.00 |
| `AT_after_AP__cf_changed` | 98.75 → 98.00 | 99.25 → 98.25 | — → — |
| `AT_after_AP__cf_unchanged` | — → — | — → — | 86.75 → 81.00 |
| `Y_via_AT_replay__cf_changed` | 98.25 → 98.75 | 99.25 → 98.50 | — → — |
| `Y_via_AT_replay__cf_unchanged` | — → — | — → — | 85.50 → 81.00 |
| `Y_restored_via_AT__cf_changed` | 96.50 → 96.75 | 97.00 → 96.50 | — → — |
| `Y_restored_via_AT__cf_unchanged` | — → — | — → — | 98.50 → 97.50 |
| `Joint_AT_Y_after_AP__cf_changed` | 98.50 → 97.75 | 99.00 → 98.00 | — → — |
| `Joint_AT_Y_after_AP__cf_unchanged` | — → — | — → — | 83.75 → 78.50 |
| `Joint_AT_Y_via_AT_replay__cf_changed` | 98.25 → 97.75 | 99.00 → 98.00 | — → — |
| `Joint_AT_Y_via_AT_replay__cf_unchanged` | — → — | — → — | 83.75 → 77.75 |
| `Joint_AT_Y_restored_via_AT__cf_changed` | 95.00 → 94.50 | 96.25 → 94.50 | — → — |
| `Joint_AT_Y_restored_via_AT__cf_unchanged` | — → — | — → — | 82.50 → 76.25 |
| `Y_restored_via_AT__mediator_changed` | 96.50 → 96.75 | 97.00 → 96.50 | — → — |
| `Y_restored_via_AT__direct_correct` | 96.45 → 96.69 | 97.23 → 96.45 | 98.55 → 97.27 |
| `Y_after_AT_replay_recipient_different__cf_changed` | 98.50 → 98.50 | 99.25 → 98.25 | — → — |
| `Y_after_AT_replay_recipient_different__cf_unchanged` | — → — | — → — | 86.25 → 81.00 |
| `Joint_AT_Y_after_AT_replay_recipient_different__cf_changed` | 98.25 → 97.75 | 99.00 → 98.00 | — → — |
| `Joint_AT_Y_after_AT_replay_recipient_different__cf_unchanged` | — → — | — → — | 83.25 → 78.00 |
| `Y_after_AT_replay_recipient_same__cf_changed` | 98.25 → 98.25 | 99.25 → 98.00 | — → — |
| `Y_after_AT_replay_recipient_same__cf_unchanged` | — → — | — → — | 85.25 → 77.75 |
| `Joint_AT_Y_after_AT_replay_recipient_same__cf_changed` | 98.00 → 97.75 | 99.00 → 97.75 | — → — |
| `Joint_AT_Y_after_AT_replay_recipient_same__cf_unchanged` | — → — | — → — | 83.50 → 75.50 |
| `Joint_AP_AT_Y_after_AP__cf_changed` | 98.50 → 97.75 | 99.00 → 98.00 | — → — |
| `Joint_AP_AT_Y_after_AP__cf_unchanged` | — → — | — → — | 83.75 → 78.50 |
| `joint__cf_changed` | 98.50 → 97.75 | 99.00 → 98.00 | — → — |
| `joint__cf_unchanged` | — → — | — → — | 83.75 → 78.50 |

</details>

### AT intervention

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_AT` | 96.50 → 96.50 | 96.25 → 96.25 | 97.25 → 97.25 |
| `direct_iia` | 96.50 → 96.50 | 96.25 → 96.25 | 97.25 → 97.25 |
| `clean_base_acc` | 99.75 → 99.75 | 100.00 → 100.00 | 99.00 → 99.00 |
| `clean_source_acc` | 99.25 → 99.25 | 99.00 → 99.00 | 99.75 → 99.75 |
| `Y_raw_after_AT` | 96.75 → 96.75 | 96.00 → 96.00 | 97.25 → 97.25 |
| `AT_clean_base` | 98.75 → 98.75 | 98.25 → 98.25 | 97.25 → 97.25 |
| `AT_clean_source` | 97.75 → 97.75 | 97.25 → 97.25 | 98.00 → 98.00 |
| `AT_after_AT` | 97.75 → 97.75 | 97.25 → 97.25 | 98.00 → 98.00 |
| `Joint_AT_Y_after_AT` | 94.50 → 94.50 | 94.75 → 94.75 | 96.25 → 96.25 |
| `joint` | 94.50 → 94.50 | 94.75 → 94.75 | 96.25 → 96.25 |

<details>
<summary>Subset and conditional metrics</summary>

| Metric | Controlled | Sensitive | Invariance |
| --- | ---: | ---: | ---: |
| `Y_after_AT__cf_changed` | 96.50 → 96.50 | 96.25 → 96.25 | — → — |
| `Y_after_AT__cf_unchanged` | — → — | — → — | 97.25 → 97.25 |
| `direct_iia__cf_changed` | 96.50 → 96.50 | 96.25 → 96.25 | — → — |
| `direct_iia__cf_unchanged` | — → — | — → — | 97.25 → 97.25 |
| `Y_raw_after_AT__cf_changed` | 96.75 → 96.75 | 96.00 → 96.00 | — → — |
| `Y_raw_after_AT__cf_unchanged` | — → — | — → — | 97.25 → 97.25 |
| `AT_after_AT__cf_changed` | 97.75 → 97.75 | 97.25 → 97.25 | — → — |
| `AT_after_AT__cf_unchanged` | — → — | — → — | 98.00 → 98.00 |
| `Joint_AT_Y_after_AT__cf_changed` | 94.50 → 94.50 | 94.75 → 94.75 | — → — |
| `Joint_AT_Y_after_AT__cf_unchanged` | — → — | — → — | 96.25 → 96.25 |
| `joint__cf_changed` | 94.50 → 94.50 | 94.75 → 94.75 | — → — |
| `joint__cf_unchanged` | — → — | — → — | 96.25 → 96.25 |

</details>

## Files

- [SDAS metrics](SDAS/metrics.csv) ([JSON](SDAS/metrics.json), [settings](SDAS/settings.json))
- [Full GDAS metrics](GDAS_222222/metrics.csv) ([JSON](GDAS_222222/metrics.json), [settings](GDAS_222222/settings.json))

The raw files also include the original diagnostic banks and exact counts (correct / n).
