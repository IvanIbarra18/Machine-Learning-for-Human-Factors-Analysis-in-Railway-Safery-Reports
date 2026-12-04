# fusion_frozen: frozen FT-Transformer and BERT, two-tower join

- Both encoders frozen. FT-Transformer CLS vector and BERT CLS vector, each projected to 256, normalized, concatenated, then dropout and one linear layer with six outputs.
- Seed 44, batch 64, best epoch 8 (validation mean AP 0.867).
- Encoders alone on validation: FT-Transformer mean AP 0.607, BERT mean AP 0.868.
- Micro F1 0.841, macro F1 0.835.
- All numbers are test scores. Each event's yes/no cutoff was picked on validation.

## Average over the events

| Model | Average F1 | Mean AP |
|---|---|---|
| Fusion (frozen) | 0.835 | 0.891 |

## F1 per event

| Event | Fusion (frozen) |
|---|---|
| Station Ops | 0.935 |
| Speed - MAS | 0.806 |
| Emerg/Penalty Brake | 0.889 |
| Mechanical (less) | 0.727 |
| Signal - OBCS | 0.772 |
| Speed - TSR | 0.883 |
| Average | 0.835 |

## AP per event

| Event | Fusion (frozen) |
|---|---|
| Station Ops | 0.986 |
| Speed - MAS | 0.866 |
| Emerg/Penalty Brake | 0.938 |
| Mechanical (less) | 0.797 |
| Signal - OBCS | 0.851 |
| Speed - TSR | 0.905 |
| Average | 0.891 |

## Precision per event

| Event | Fusion (frozen) |
|---|---|
| Station Ops | 0.930 |
| Speed - MAS | 0.749 |
| Emerg/Penalty Brake | 0.891 |
| Mechanical (less) | 0.681 |
| Signal - OBCS | 0.746 |
| Speed - TSR | 0.881 |
| Average | 0.813 |

## Recall per event

| Event | Fusion (frozen) |
|---|---|
| Station Ops | 0.939 |
| Speed - MAS | 0.872 |
| Emerg/Penalty Brake | 0.887 |
| Mechanical (less) | 0.779 |
| Signal - OBCS | 0.801 |
| Speed - TSR | 0.885 |
| Average | 0.861 |

## Cutoff picked on validation per event

| Event | Fusion (frozen) |
|---|---|
| Station Ops | 0.43 |
| Speed - MAS | 0.21 |
| Emerg/Penalty Brake | 0.31 |
| Mechanical (less) | 0.21 |
| Signal - OBCS | 0.34 |
| Speed - TSR | 0.45 |
