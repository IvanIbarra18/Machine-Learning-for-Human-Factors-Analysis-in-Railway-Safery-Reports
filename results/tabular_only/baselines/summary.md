# baselines: baselines on the structured fields

- LogReg, RandomForest, XGBoost: one yes/no model per event, settings chosen per event by validation AP.
- Seeds 42, 43, 44; the tables show the average over the seeds. The split always uses seed 42.
- Mean +/- SD over the seeds. LogReg: average F1 0.629 +/- 0.000, mean AP 0.634 +/- 0.000.
- Mean +/- SD over the seeds. RandomForest: average F1 0.624 +/- 0.007, mean AP 0.651 +/- 0.001.
- Mean +/- SD over the seeds. XGBoost: average F1 0.631 +/- 0.004, mean AP 0.655 +/- 0.002.
- Written 2026-12-04 02:57.
- All numbers are test scores. Each event's yes/no cutoff was picked on validation.

## Average over the events

| Model | Average F1 | Mean AP |
|---|---|---|
| LogReg | 0.629 | 0.634 |
| RandomForest | 0.624 | 0.651 |
| XGBoost | 0.631 | 0.655 |

## F1 per event

| Event | LogReg | RandomForest | XGBoost |
|---|---|---|---|
| Station Ops | 0.879 | 0.889 | 0.890 |
| Speed - MAS | 0.594 | 0.590 | 0.590 |
| Emerg/Penalty Brake | 0.527 | 0.556 | 0.552 |
| Mechanical (less) | 0.641 | 0.607 | 0.623 |
| Signal - OBCS | 0.606 | 0.604 | 0.610 |
| Speed - TSR | 0.527 | 0.502 | 0.522 |
| Average | 0.629 | 0.624 | 0.631 |

## AP per event

| Event | LogReg | RandomForest | XGBoost |
|---|---|---|---|
| Station Ops | 0.956 | 0.959 | 0.962 |
| Speed - MAS | 0.527 | 0.552 | 0.553 |
| Emerg/Penalty Brake | 0.484 | 0.594 | 0.572 |
| Mechanical (less) | 0.647 | 0.641 | 0.660 |
| Signal - OBCS | 0.662 | 0.637 | 0.646 |
| Speed - TSR | 0.526 | 0.521 | 0.533 |
| Average | 0.634 | 0.651 | 0.655 |

## Precision per event

| Event | LogReg | RandomForest | XGBoost |
|---|---|---|---|
| Station Ops | 0.871 | 0.916 | 0.869 |
| Speed - MAS | 0.473 | 0.495 | 0.474 |
| Emerg/Penalty Brake | 0.455 | 0.505 | 0.459 |
| Mechanical (less) | 0.636 | 0.651 | 0.646 |
| Signal - OBCS | 0.688 | 0.723 | 0.742 |
| Speed - TSR | 0.421 | 0.542 | 0.396 |
| Average | 0.591 | 0.639 | 0.598 |

## Recall per event

| Event | LogReg | RandomForest | XGBoost |
|---|---|---|---|
| Station Ops | 0.887 | 0.863 | 0.912 |
| Speed - MAS | 0.800 | 0.731 | 0.780 |
| Emerg/Penalty Brake | 0.625 | 0.618 | 0.699 |
| Mechanical (less) | 0.647 | 0.569 | 0.602 |
| Signal - OBCS | 0.542 | 0.519 | 0.519 |
| Speed - TSR | 0.703 | 0.469 | 0.775 |
| Average | 0.701 | 0.628 | 0.715 |

## Cutoff picked on validation per event

| Event | LogReg | RandomForest | XGBoost |
|---|---|---|---|
| Station Ops | 0.38 | 0.44 | 0.35 |
| Speed - MAS | 0.28 | 0.30 | 0.35 |
| Emerg/Penalty Brake | 0.27 | 0.28 | 0.24 |
| Mechanical (less) | 0.23 | 0.34 | 0.36 |
| Signal - OBCS | 0.35 | 0.44 | 0.54 |
| Speed - TSR | 0.24 | 0.33 | 0.32 |
