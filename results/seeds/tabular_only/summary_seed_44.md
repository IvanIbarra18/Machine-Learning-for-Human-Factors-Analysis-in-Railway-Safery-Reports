# tabular_only: FT-Transformer on the structured fields

- FTTransformer with default settings, structured fields only, leakage fields removed.
- Seed 44, batch 32, best epoch 14 (validation mean AP 0.607).
- Micro F1 0.653, macro F1 0.637.
- All numbers are test scores. Each event's yes/no cutoff was picked on validation.

## Average over the events

| Model | Average F1 | Mean AP |
|---|---|---|
| FTTransformer | 0.637 | 0.641 |

## F1 per event

| Event | FTTransformer |
|---|---|
| Station Ops | 0.895 |
| Speed - MAS | 0.599 |
| Emerg/Penalty Brake | 0.553 |
| Mechanical (less) | 0.601 |
| Signal - OBCS | 0.619 |
| Speed - TSR | 0.554 |
| Average | 0.637 |

## AP per event

| Event | FTTransformer |
|---|---|
| Station Ops | 0.958 |
| Speed - MAS | 0.543 |
| Emerg/Penalty Brake | 0.534 |
| Mechanical (less) | 0.624 |
| Signal - OBCS | 0.627 |
| Speed - TSR | 0.558 |
| Average | 0.641 |

## Precision per event

| Event | FTTransformer |
|---|---|
| Station Ops | 0.874 |
| Speed - MAS | 0.515 |
| Emerg/Penalty Brake | 0.497 |
| Mechanical (less) | 0.613 |
| Signal - OBCS | 0.614 |
| Speed - TSR | 0.502 |
| Average | 0.602 |

## Recall per event

| Event | FTTransformer |
|---|---|
| Station Ops | 0.916 |
| Speed - MAS | 0.715 |
| Emerg/Penalty Brake | 0.622 |
| Mechanical (less) | 0.590 |
| Signal - OBCS | 0.625 |
| Speed - TSR | 0.617 |
| Average | 0.681 |

## Cutoff picked on validation per event

| Event | FTTransformer |
|---|---|
| Station Ops | 0.55 |
| Speed - MAS | 0.32 |
| Emerg/Penalty Brake | 0.30 |
| Mechanical (less) | 0.30 |
| Signal - OBCS | 0.33 |
| Speed - TSR | 0.26 |
