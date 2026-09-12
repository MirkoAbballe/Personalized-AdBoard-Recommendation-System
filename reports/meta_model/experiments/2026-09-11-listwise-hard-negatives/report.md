# LambdaRank listwise con hard negative

Selezione validation: **listwise_leaves15**. Pesi: `{"cold_start": 0.0, "ratings_1": 0.0, "ratings_10": 0.0, "ratings_3": 0.0, "ratings_6": 0.4}`.
Training: 2,293 utenti, 34,403 prodotti. Meta-modello e soglie invariati.

## Validation prima della soglia

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 55.25% | 0.318224 |
| current | ratings_1 | 54.50% | 0.314849 |
| current | ratings_10 | 64.00% | 0.365591 |
| current | ratings_3 | 54.75% | 0.317622 |
| current | ratings_6 | 58.38% | 0.369357 |
| listwise_leaves15 | cold_start | 55.25% | 0.318224 |
| listwise_leaves15 | ratings_1 | 54.50% | 0.314849 |
| listwise_leaves15 | ratings_10 | 64.00% | 0.365591 |
| listwise_leaves15 | ratings_3 | 54.75% | 0.317622 |
| listwise_leaves15 | ratings_6 | 61.27% | 0.375957 |

## Test prima della soglia

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 52.50% | 0.329746 |
| current | ratings_1 | 52.75% | 0.328828 |
| current | ratings_10 | 52.94% | 0.308671 |
| current | ratings_3 | 54.00% | 0.339133 |
| current | ratings_6 | 62.65% | 0.402336 |
| listwise_leaves15 | cold_start | 52.50% | 0.329746 |
| listwise_leaves15 | ratings_1 | 52.75% | 0.328828 |
| listwise_leaves15 | ratings_10 | 52.94% | 0.308671 |
| listwise_leaves15 | ratings_3 | 54.00% | 0.339133 |
| listwise_leaves15 | ratings_6 | 54.82% | 0.333164 |

## Test dopo le soglie operative

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 52.50% | 0.329746 |
| current | ratings_1 | 52.75% | 0.328828 |
| current | ratings_10 | 45.10% | 0.270675 |
| current | ratings_3 | 54.00% | 0.339133 |
| current | ratings_6 | 57.83% | 0.377618 |
| listwise_leaves15 | cold_start | 52.50% | 0.329746 |
| listwise_leaves15 | ratings_1 | 52.75% | 0.328828 |
| listwise_leaves15 | ratings_10 | 45.10% | 0.270675 |
| listwise_leaves15 | ratings_3 | 54.00% | 0.339133 |
| listwise_leaves15 | ratings_6 | 52.41% | 0.328508 |

## Decisione

**Candidato respinto.** Con sei voti, il delta di nDCG@10 sul test è
-0,069171 e l'intervallo bootstrap appaiato al 95% è
[-0,114408; -0,026730], interamente negativo. Il vantaggio osservato sulla
validation non si generalizza. Il meta-modello, la soglia 0,725 e il ranking
operativo dell'applicazione non sono stati modificati.

## Limiti

- Il classificatore non cambia: ROC-AUC, log-loss, precisione e specificità rimangono quelle del modello attivo.
- I negativi difficili sono rating reali sotto quattro; i prodotti non osservati non sono negativi certi.
- Validation e test storici sono già stati consultati: risultati esplorativi, non conferma indipendente.
- Nessuna integrazione automatica: occorre un vantaggio coerente e un nuovo test prima della promozione.
