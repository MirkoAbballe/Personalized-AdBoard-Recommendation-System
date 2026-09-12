# LambdaRank con augmentation da rating reali

Selezione validation: **augmented_leaves7**; pesi `{"cold_start": 0.0, "ratings_1": 0.0, "ratings_10": 0.6, "ratings_3": 0.0, "ratings_6": 0.6}`.
9,594 query generate da 3,206 utenti indipendenti; 142,572 righe.
Il meta-modello, la probabilità e le soglie operative non sono stati modificati.

## Validation prima della soglia

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 55.25% | 0.318224 |
| current | ratings_1 | 54.50% | 0.314849 |
| current | ratings_10 | 64.00% | 0.365591 |
| current | ratings_3 | 54.75% | 0.317622 |
| current | ratings_6 | 58.38% | 0.369357 |
| augmented_leaves7 | cold_start | 55.25% | 0.318224 |
| augmented_leaves7 | ratings_1 | 54.50% | 0.314849 |
| augmented_leaves7 | ratings_10 | 72.00% | 0.448502 |
| augmented_leaves7 | ratings_3 | 54.75% | 0.317622 |
| augmented_leaves7 | ratings_6 | 59.54% | 0.385433 |

## Test prima della soglia

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 52.50% | 0.329746 |
| current | ratings_1 | 52.75% | 0.328828 |
| current | ratings_10 | 52.94% | 0.308671 |
| current | ratings_3 | 54.00% | 0.339133 |
| current | ratings_6 | 62.65% | 0.402336 |
| augmented_leaves7 | cold_start | 52.50% | 0.329746 |
| augmented_leaves7 | ratings_1 | 52.75% | 0.328828 |
| augmented_leaves7 | ratings_10 | 58.82% | 0.360498 |
| augmented_leaves7 | ratings_3 | 54.00% | 0.339133 |
| augmented_leaves7 | ratings_6 | 66.27% | 0.408564 |

## Test dopo le soglie operative

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 52.50% | 0.329746 |
| current | ratings_1 | 52.75% | 0.328828 |
| current | ratings_10 | 45.10% | 0.270675 |
| current | ratings_3 | 54.00% | 0.339133 |
| current | ratings_6 | 57.83% | 0.377618 |
| augmented_leaves7 | cold_start | 52.50% | 0.329746 |
| augmented_leaves7 | ratings_1 | 52.75% | 0.328828 |
| augmented_leaves7 | ratings_10 | 47.06% | 0.302553 |
| augmented_leaves7 | ratings_3 | 54.00% | 0.339133 |
| augmented_leaves7 | ratings_6 | 58.43% | 0.373665 |

## Decisione

Candidato promettente ma non promosso automaticamente. Prima della soglia,
il test storico migliora nDCG@10 da 0,402336 a 0,408564 con sei voti e da
0,308671 a 0,360498 con dieci voti. Dopo la soglia, con dieci voti migliora
da 0,270675 a 0,302553; con sei scende lievemente da 0,377618 a 0,373665.
Gli intervalli bootstrap dei guadagni prima della soglia includono lo zero.
Serve quindi un test indipendente prima di integrare il ranker.

## Limiti

- Le query aumentate condividono gli stessi utenti e non aumentano il numero di osservazioni indipendenti.
- I voti target sono reali; i prodotti non osservati hanno rilevanza debole e non sono negativi certi.
- Il benchmark è già stato consultato: il confronto rimane esplorativo.
