# fusion_cross_attention: frozen FT-Transformer and BERT, cross-attention then two-tower join

- Both encoders frozen. BERT CLS vector attends to the FT-Transformer field tokens (8 heads), is added back and normalized. That vector and the FT-Transformer CLS vector are each projected to 256, normalized, concatenated, then dropout and one linear layer with six outputs.
- Seed 44, batch 32, best epoch 8 (validation mean AP 0.865).
- Encoders alone on validation: FT-Transformer mean AP 0.607, BERT mean AP 0.868.
- Micro F1 0.845, macro F1 0.839.
- All numbers are test scores. Each event's yes/no cutoff was picked on validation.

## Average over the events

| Model | Average F1 | Mean AP |
|---|---|---|
| Cross-attention (frozen) | 0.839 | 0.883 |

## F1 per event

| Event | Cross-attention (frozen) |
|---|---|
| Station Ops | 0.938 |
| Speed - MAS | 0.799 |
| Emerg/Penalty Brake | 0.878 |
| Mechanical (less) | 0.732 |
| Signal - OBCS | 0.812 |
| Speed - TSR | 0.876 |
| Average | 0.839 |

## AP per event

| Event | Cross-attention (frozen) |
|---|---|
| Station Ops | 0.984 |
| Speed - MAS | 0.824 |
| Emerg/Penalty Brake | 0.924 |
| Mechanical (less) | 0.796 |
| Signal - OBCS | 0.853 |
| Speed - TSR | 0.919 |
| Average | 0.883 |

## Precision per event

| Event | Cross-attention (frozen) |
|---|---|
| Station Ops | 0.926 |
| Speed - MAS | 0.802 |
| Emerg/Penalty Brake | 0.894 |
| Mechanical (less) | 0.690 |
| Signal - OBCS | 0.779 |
| Speed - TSR | 0.908 |
| Average | 0.833 |

## Recall per event

| Event | Cross-attention (frozen) |
|---|---|
| Station Ops | 0.950 |
| Speed - MAS | 0.797 |
| Emerg/Penalty Brake | 0.862 |
| Mechanical (less) | 0.779 |
| Signal - OBCS | 0.847 |
| Speed - TSR | 0.847 |
| Average | 0.847 |

## Cutoff picked on validation per event

| Event | Cross-attention (frozen) |
|---|---|
| Station Ops | 0.27 |
| Speed - MAS | 0.80 |
| Emerg/Penalty Brake | 0.46 |
| Mechanical (less) | 0.14 |
| Signal - OBCS | 0.15 |
| Speed - TSR | 0.60 |
