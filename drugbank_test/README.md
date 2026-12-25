# Experiment runners

Start with the [model package](../sparc_ddi/) for the architecture or the [experiment guide](../docs/experiments.md) for data and commands. The original script names identify the corresponding experiment archives.

| Command after `python -m sparc_ddi` | Runner | Role |
| --- | --- | --- |
| `baseline` | [train_ddi86.py](train_ddi86.py) | Audit single-cold splits and train the backbone |
| `train` | [B12 training](run_v2_race_b_v3.py) | Fit the outer encoder with target alignment |
| `calibrate` | [Stage 6](run_v2_stage6_unified_ours.py) | Fit inner models and the role prior |
| `evaluate` | [Stage 7](run_v2_stage7_plan_b_hardening.py) | Select the continuous gate on inner validation data and score held-out pairs |
| `analysis` | [Stage 8](run_v2_stage8_analysis.py) | Analyze calibration, subgroups and sensitivity |
| `explain` | [Stage 9](run_v2_stage9_interpretability_stats.py) | Compute attribution, faithfulness and paired statistics |

Earlier comparisons and diagnostics retain their file paths for scripts that verify source hashes or invoke other experiments by filename.
