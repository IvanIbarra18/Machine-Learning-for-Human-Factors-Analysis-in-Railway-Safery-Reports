# fusion_cross_attention: frozen FT-Transformer and BERT, cross-attention then two-tower join

- Both encoders frozen. BERT CLS vector attends to the FT-Transformer field tokens (8 heads), is added back and normalized. That vector and the FT-Transformer CLS vector are each projected to 256, normalized, concatenated, then dropout and one linear layer with six outputs.
- Seed 43, batch 32, best epoch 8 (validation mean AP 0.870).
- Encoders alone on validation: FT-Transformer mean AP 0.617, BERT mean AP 0.870.
- Micro F1 0.841, macro F1 0.833.
- All numbers are test scores. Each event's yes/no cutoff was picked on validation.

## Average over the events

| Model | Average F1 | Mean AP |
|---|---|---|
| Cross-attention (frozen) | 0.833 | 0.881 |

## F1 per event

| Event | Cross-attention (frozen) |
|---|---|
| Station Ops | 0.946 |
| Speed - MAS | 0.794 |
| Emerg/Penalty Brake | 0.880 |
| Mechanical (less) | 0.723 |
| Signal - OBCS | 0.795 |
| Speed - TSR | 0.863 |
| Average | 0.833 |

## AP per event

| Event | Cross-attention (frozen) |
|---|---|
| Station Ops | 0.983 |
| Speed - MAS | 0.834 |
| Emerg/Penalty Brake | 0.933 |
| Mechanical (less) | 0.786 |
| Signal - OBCS | 0.849 |
| Speed - TSR | 0.901 |
| Average | 0.881 |

## Precision per event

| Event | Cross-attention (frozen) |
|---|---|
| Station Ops | 0.952 |
| Speed - MAS | 0.720 |
| Emerg/Penalty Brake | 0.907 |
| Mechanical (less) | 0.758 |
| Signal - OBCS | 0.819 |
| Speed - TSR | 0.884 |
| Average | 0.840 |

## Recall per event

| Event | Cross-attention (frozen) |
|---|---|
| Station Ops | 0.939 |
| Speed - MAS | 0.885 |
| Emerg/Penalty Brake | 0.855 |
| Mechanical (less) | 0.691 |
| Signal - OBCS | 0.773 |
| Speed - TSR | 0.842 |
| Average | 0.831 |

## Cutoff picked on validation per event

| Event | Cross-attention (frozen) |
|---|---|
| Station Ops | 0.48 |
| Speed - MAS | 0.09 |
| Emerg/Penalty Brake | 0.68 |
| Mechanical (less) | 0.51 |
| Signal - OBCS | 0.47 |
| Speed - TSR | 0.44 |
