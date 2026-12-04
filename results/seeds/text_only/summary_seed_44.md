# text_only: BERT on the reporter narratives

- bert-base-uncased, CLS vector, dropout, one linear layer with six outputs.
- Reporter narratives only, cut to 512 tokens.
- Seed 44, batch 4 x 4 accumulation, best epoch 3 (validation mean AP 0.868).
- Micro F1 0.838, macro F1 0.829.
- All numbers are test scores. Each event's yes/no cutoff was picked on validation.

## Average over the events

| Model | Average F1 | Mean AP |
|---|---|---|
| BERT | 0.829 | 0.888 |

## F1 per event

| Event | BERT |
|---|---|
| Station Ops | 0.948 |
| Speed - MAS | 0.815 |
| Emerg/Penalty Brake | 0.886 |
| Mechanical (less) | 0.706 |
| Signal - OBCS | 0.763 |
| Speed - TSR | 0.856 |
| Average | 0.829 |

## AP per event

| Event | BERT |
|---|---|
| Station Ops | 0.984 |
| Speed - MAS | 0.869 |
| Emerg/Penalty Brake | 0.935 |
| Mechanical (less) | 0.765 |
| Signal - OBCS | 0.846 |
| Speed - TSR | 0.931 |
| Average | 0.888 |

## Precision per event

| Event | BERT |
|---|---|
| Station Ops | 0.962 |
| Speed - MAS | 0.837 |
| Emerg/Penalty Brake | 0.899 |
| Mechanical (less) | 0.698 |
| Signal - OBCS | 0.714 |
| Speed - TSR | 0.891 |
| Average | 0.834 |

## Recall per event

| Event | BERT |
|---|---|
| Station Ops | 0.934 |
| Speed - MAS | 0.793 |
| Emerg/Penalty Brake | 0.873 |
| Mechanical (less) | 0.715 |
| Signal - OBCS | 0.819 |
| Speed - TSR | 0.823 |
| Average | 0.826 |

## Cutoff picked on validation per event

| Event | BERT |
|---|---|
| Station Ops | 0.79 |
| Speed - MAS | 0.61 |
| Emerg/Penalty Brake | 0.33 |
| Mechanical (less) | 0.32 |
| Signal - OBCS | 0.30 |
| Speed - TSR | 0.42 |
