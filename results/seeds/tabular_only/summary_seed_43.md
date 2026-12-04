# tabular_only: FT-Transformer on the structured fields

- FTTransformer with default settings, structured fields only, leakage fields removed.
- Seed 43, batch 32, best epoch 16 (validation mean AP 0.617).
- Micro F1 0.646, macro F1 0.628.
- All numbers are test scores. Each event's yes/no cutoff was picked on validation.

## Average over the events

| Model | Average F1 | Mean AP |
|---|---|---|
| FTTransformer | 0.628 | 0.646 |

## F1 per event

| Event | FTTransformer |
|---|---|
| Station Ops | 0.885 |
| Speed - MAS | 0.605 |
| Emerg/Penalty Brake | 0.519 |
| Mechanical (less) | 0.616 |
| Signal - OBCS | 0.618 |
| Speed - TSR | 0.522 |
| Average | 0.628 |

## AP per event

| Event | FTTransformer |
|---|---|
| Station Ops | 0.955 |
| Speed - MAS | 0.573 |
| Emerg/Penalty Brake | 0.534 |
| Mechanical (less) | 0.625 |
| Signal - OBCS | 0.643 |
| Speed - TSR | 0.544 |
| Average | 0.646 |

## Precision per event

| Event | FTTransformer |
|---|---|
| Station Ops | 0.891 |
| Speed - MAS | 0.516 |
| Emerg/Penalty Brake | 0.492 |
| Mechanical (less) | 0.645 |
| Signal - OBCS | 0.670 |
| Speed - TSR | 0.544 |
| Average | 0.626 |

## Recall per event

| Event | FTTransformer |
|---|---|
| Station Ops | 0.879 |
| Speed - MAS | 0.731 |
| Emerg/Penalty Brake | 0.549 |
| Mechanical (less) | 0.590 |
| Signal - OBCS | 0.574 |
| Speed - TSR | 0.502 |
| Average | 0.638 |

## Cutoff picked on validation per event

| Event | FTTransformer |
|---|---|
| Station Ops | 0.36 |
| Speed - MAS | 0.37 |
| Emerg/Penalty Brake | 0.45 |
| Mechanical (less) | 0.35 |
| Signal - OBCS | 0.37 |
| Speed - TSR | 0.29 |
