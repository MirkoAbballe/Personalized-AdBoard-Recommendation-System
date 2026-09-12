# LambdaRank graduato e selezionato dopo la soglia

Validation winner: **graded_leaves15**, pesi `{"cold_start": 0.0, "ratings_1": 0.0, "ratings_10": 0.6, "ratings_3": 0.0, "ratings_6": 0.6}`.
Training: 6,412 query da 3,206 utenti, 210,690 prodotti.
Meta-modello, probabilità e soglie invariati.

## Validation prima della soglia

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 55.25% | 0.318224 |
| current | ratings_1 | 54.50% | 0.314849 |
| current | ratings_10 | 64.00% | 0.365591 |
| current | ratings_3 | 54.75% | 0.317622 |
| current | ratings_6 | 58.38% | 0.369357 |
| graded_leaves15 | cold_start | 55.25% | 0.318224 |
| graded_leaves15 | ratings_1 | 54.50% | 0.314849 |
| graded_leaves15 | ratings_10 | 72.00% | 0.451800 |
| graded_leaves15 | ratings_3 | 54.75% | 0.317622 |
| graded_leaves15 | ratings_6 | 72.25% | 0.430794 |

## Validation dopo la soglia

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 55.25% | 0.318224 |
| current | ratings_1 | 54.50% | 0.314849 |
| current | ratings_10 | 64.00% | 0.365591 |
| current | ratings_3 | 54.75% | 0.317622 |
| current | ratings_6 | 54.91% | 0.358107 |
| graded_leaves15 | cold_start | 55.25% | 0.318224 |
| graded_leaves15 | ratings_1 | 54.50% | 0.314849 |
| graded_leaves15 | ratings_10 | 70.00% | 0.445779 |
| graded_leaves15 | ratings_3 | 54.75% | 0.317622 |
| graded_leaves15 | ratings_6 | 61.85% | 0.392191 |

## Test prima della soglia

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 52.50% | 0.329746 |
| current | ratings_1 | 52.75% | 0.328828 |
| current | ratings_10 | 52.94% | 0.308671 |
| current | ratings_3 | 54.00% | 0.339133 |
| current | ratings_6 | 62.65% | 0.402336 |
| graded_leaves15 | cold_start | 52.50% | 0.329746 |
| graded_leaves15 | ratings_1 | 52.75% | 0.328828 |
| graded_leaves15 | ratings_10 | 60.78% | 0.373329 |
| graded_leaves15 | ratings_3 | 54.00% | 0.339133 |
| graded_leaves15 | ratings_6 | 72.89% | 0.442409 |

## Test dopo la soglia

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 52.50% | 0.329746 |
| current | ratings_1 | 52.75% | 0.328828 |
| current | ratings_10 | 45.10% | 0.270675 |
| current | ratings_3 | 54.00% | 0.339133 |
| current | ratings_6 | 57.83% | 0.377618 |
| graded_leaves15 | cold_start | 52.50% | 0.329746 |
| graded_leaves15 | ratings_1 | 52.75% | 0.328828 |
| graded_leaves15 | ratings_10 | 49.02% | 0.308025 |
| graded_leaves15 | ratings_3 | 54.00% | 0.339133 |
| graded_leaves15 | ratings_6 | 62.65% | 0.392254 |

## Decisione

Non promosso automaticamente: i vantaggi richiedono conferma su un test indipendente.

## Limiti

- Le query condividono utenti e non sono osservazioni indipendenti.
- Gli item non osservati hanno peso ridotto, ma non sono negativi certi.
- Il test storico era già stato consultato; il confronto è esplorativo.
