# fusion_frozen: frozen FT-Transformer and BERT, two-tower join

- Both encoders frozen. FT-Transformer CLS vector and BERT CLS vector, each projected to 256, normalized, concatenated, then dropout and one linear layer with six outputs.
- Seed 43, batch 64, best epoch 13 (validation mean AP 0.873).
- Encoders alone on validation: FT-Transformer mean AP 0.617, BERT mean AP 0.870.
- Micro F1 0.838, macro F1 0.832.
- All numbers are test scores. Each event's yes/no cutoff was picked on validation.

## Average over the events

| Model | Average F1 | Mean AP |
|---|---|---|
| Fusion (frozen) | 0.832 | 0.887 |

## F1 per event

| Event | Fusion (frozen) |
|---|---|
| Station Ops | 0.941 |
| Speed - MAS | 0.789 |
| Emerg/Penalty Brake | 0.894 |
| Mechanical (less) | 0.714 |
| Signal - OBCS | 0.795 |
| Speed - TSR | 0.860 |
| Average | 0.832 |

## AP per event

| Event | Fusion (frozen) |
|---|---|
| Station Ops | 0.986 |
| Speed - MAS | 0.846 |
| Emerg/Penalty Brake | 0.931 |
| Mechanical (less) | 0.804 |
| Signal - OBCS | 0.842 |
| Speed - TSR | 0.913 |
| Average | 0.887 |

## Precision per event

| Event | Fusion (frozen) |
|---|---|
| Station Ops | 0.952 |
| Speed - MAS | 0.748 |
| Emerg/Penalty Brake | 0.883 |
| Mechanical (less) | 0.653 |
| Signal - OBCS | 0.840 |
| Speed - TSR | 0.901 |
| Average | 0.829 |

## Recall per event

| Event | Fusion (frozen) |
|---|---|
| Station Ops | 0.932 |
| Speed - MAS | 0.836 |
| Emerg/Penalty Brake | 0.905 |
| Mechanical (less) | 0.787 |
| Signal - OBCS | 0.755 |
| Speed - TSR | 0.823 |
| Average | 0.840 |

## Cutoff picked on validation per event

| Event | Fusion (frozen) |
|---|---|
| Station Ops | 0.57 |
| Speed - MAS | 0.31 |
| Emerg/Penalty Brake | 0.26 |
| Mechanical (less) | 0.16 |
| Signal - OBCS | 0.41 |
| Speed - TSR | 0.42 |
