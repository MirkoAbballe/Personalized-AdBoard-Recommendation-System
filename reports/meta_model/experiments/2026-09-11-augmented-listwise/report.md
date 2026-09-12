# LambdaRank con augmentation da rating reali

Selezione validation: **augmented_leaves3**; pesi `{"cold_start": 0.0, "ratings_1": 0.0, "ratings_10": 0.4, "ratings_3": 0.0, "ratings_6": 0.0}`.
8,000 query generate da 1,347 utenti indipendenti; 119,219 righe.
Il meta-modello, la probabilità e le soglie operative non sono stati modificati.

## Validation prima della soglia

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 55.25% | 0.318224 |
| current | ratings_1 | 54.50% | 0.314849 |
| current | ratings_10 | 64.00% | 0.365591 |
| current | ratings_3 | 54.75% | 0.317622 |
| current | ratings_6 | 58.38% | 0.369357 |
| augmented_leaves3 | cold_start | 55.25% | 0.318224 |
| augmented_leaves3 | ratings_1 | 54.50% | 0.314849 |
| augmented_leaves3 | ratings_10 | 68.00% | 0.398968 |
| augmented_leaves3 | ratings_3 | 54.75% | 0.317622 |
| augmented_leaves3 | ratings_6 | 58.38% | 0.369357 |

## Test prima della soglia

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 52.50% | 0.329746 |
| current | ratings_1 | 52.75% | 0.328828 |
| current | ratings_10 | 52.94% | 0.308671 |
| current | ratings_3 | 54.00% | 0.339133 |
| current | ratings_6 | 62.65% | 0.402336 |
| augmented_leaves3 | cold_start | 52.50% | 0.329746 |
| augmented_leaves3 | ratings_1 | 52.75% | 0.328828 |
| augmented_leaves3 | ratings_10 | 50.98% | 0.326856 |
| augmented_leaves3 | ratings_3 | 54.00% | 0.339133 |
| augmented_leaves3 | ratings_6 | 62.65% | 0.402336 |

## Test dopo le soglie operative

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 52.50% | 0.329746 |
| current | ratings_1 | 52.75% | 0.328828 |
| current | ratings_10 | 45.10% | 0.270675 |
| current | ratings_3 | 54.00% | 0.339133 |
| current | ratings_6 | 57.83% | 0.377618 |
| augmented_leaves3 | cold_start | 52.50% | 0.329746 |
| augmented_leaves3 | ratings_1 | 52.75% | 0.328828 |
| augmented_leaves3 | ratings_10 | 43.14% | 0.280246 |
| augmented_leaves3 | ratings_3 | 54.00% | 0.339133 |
| augmented_leaves3 | ratings_6 | 57.83% | 0.377618 |

## Decisione

Candidato non promosso automaticamente: serve un nuovo test indipendente.

## Limiti

- Le query aumentate condividono gli stessi utenti e non aumentano il numero di osservazioni indipendenti.
- I voti target sono reali; i prodotti non osservati hanno rilevanza debole e non sono negativi certi.
- Il benchmark è già stato consultato: il confronto rimane esplorativo.
