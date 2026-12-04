# text_only: BERT on the reporter narratives

- bert-base-uncased, CLS vector, dropout, one linear layer with six outputs.
- Reporter narratives only, cut to 512 tokens.
- Seed 43, batch 4 x 4 accumulation, best epoch 3 (validation mean AP 0.870).
- Micro F1 0.841, macro F1 0.830.
- All numbers are test scores. Each event's yes/no cutoff was picked on validation.

## Average over the events

| Model | Average F1 | Mean AP |
|---|---|---|
| BERT | 0.830 | 0.883 |

## F1 per event

| Event | BERT |
|---|---|
| Station Ops | 0.941 |
| Speed - MAS | 0.800 |
| Emerg/Penalty Brake | 0.891 |
| Mechanical (less) | 0.695 |
| Signal - OBCS | 0.776 |
| Speed - TSR | 0.876 |
| Average | 0.830 |

## AP per event

| Event | BERT |
|---|---|
| Station Ops | 0.982 |
| Speed - MAS | 0.854 |
| Emerg/Penalty Brake | 0.931 |
| Mechanical (less) | 0.770 |
| Signal - OBCS | 0.838 |
| Speed - TSR | 0.924 |
| Average | 0.883 |

## Precision per event

| Event | BERT |
|---|---|
| Station Ops | 0.954 |
| Speed - MAS | 0.775 |
| Emerg/Penalty Brake | 0.894 |
| Mechanical (less) | 0.767 |
| Signal - OBCS | 0.851 |
| Speed - TSR | 0.844 |
| Average | 0.848 |

## Recall per event

| Event | BERT |
|---|---|
| Station Ops | 0.929 |
| Speed - MAS | 0.826 |
| Emerg/Penalty Brake | 0.887 |
| Mechanical (less) | 0.635 |
| Signal - OBCS | 0.713 |
| Speed - TSR | 0.909 |
| Average | 0.817 |

## Cutoff picked on validation per event

| Event | BERT |
|---|---|
| Station Ops | 0.61 |
| Speed - MAS | 0.35 |
| Emerg/Penalty Brake | 0.43 |
| Mechanical (less) | 0.61 |
| Signal - OBCS | 0.75 |
| Speed - TSR | 0.37 |
