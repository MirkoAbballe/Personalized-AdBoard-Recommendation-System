# LambdaRank su coppie reali positivo-negativo

Selezione sulla validation: **lambda_leaves3_w0.25**. Coppie di training: 10,000.
Il classificatore e le soglie operative restano invariati; il candidato modifica soltanto l'ordine.

## Validation prima della soglia

| Configurazione | Peso ranker | nDCG medio warm | Ammessa |
|---|---:|---:|---|
| current | 0.00 | 0.341855 | True |
| lambda_leaves3_w0.10 | 0.10 | 0.344501 | True |
| lambda_leaves3_w0.25 | 0.25 | 0.345091 | True |
| lambda_leaves3_w0.40 | 0.40 | 0.341217 | False |
| lambda_leaves3_w0.60 | 0.60 | 0.337678 | False |
| lambda_leaves3_w0.80 | 0.80 | 0.339621 | False |
| lambda_leaves3_w1.00 | 1.00 | 0.336519 | False |
| lambda_leaves7_w0.10 | 0.10 | 0.343901 | True |
| lambda_leaves7_w0.25 | 0.25 | 0.344103 | False |
| lambda_leaves7_w0.40 | 0.40 | 0.342736 | False |
| lambda_leaves7_w0.60 | 0.60 | 0.339326 | False |
| lambda_leaves7_w0.80 | 0.80 | 0.342052 | False |
| lambda_leaves7_w1.00 | 1.00 | 0.337305 | False |
| lambda_leaves15_w0.10 | 0.10 | 0.340484 | False |
| lambda_leaves15_w0.25 | 0.25 | 0.333662 | False |
| lambda_leaves15_w0.40 | 0.40 | 0.331069 | False |
| lambda_leaves15_w0.60 | 0.60 | 0.325510 | False |
| lambda_leaves15_w0.80 | 0.80 | 0.306608 | False |
| lambda_leaves15_w1.00 | 1.00 | 0.296117 | False |

## Test prima della soglia

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 52.50% | 0.329746 |
| current | ratings_1 | 52.75% | 0.328828 |
| current | ratings_10 | 52.94% | 0.308671 |
| current | ratings_3 | 54.00% | 0.339133 |
| current | ratings_6 | 62.65% | 0.402336 |
| lambda_leaves3_w0.25 | cold_start | 52.50% | 0.329705 |
| lambda_leaves3_w0.25 | ratings_1 | 51.75% | 0.330041 |
| lambda_leaves3_w0.25 | ratings_10 | 54.90% | 0.327312 |
| lambda_leaves3_w0.25 | ratings_3 | 53.00% | 0.333028 |
| lambda_leaves3_w0.25 | ratings_6 | 63.25% | 0.403695 |

## Test dopo le soglie operative

| Configurazione | Profilo | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 52.50% | 0.329746 |
| current | ratings_1 | 52.75% | 0.328828 |
| current | ratings_10 | 45.10% | 0.270675 |
| current | ratings_3 | 54.00% | 0.339133 |
| current | ratings_6 | 57.83% | 0.377618 |
| lambda_leaves3_w0.25 | cold_start | 52.50% | 0.329705 |
| lambda_leaves3_w0.25 | ratings_1 | 51.75% | 0.330041 |
| lambda_leaves3_w0.25 | ratings_10 | 45.10% | 0.276544 |
| lambda_leaves3_w0.25 | ratings_3 | 53.00% | 0.333028 |
| lambda_leaves3_w0.25 | ratings_6 | 57.83% | 0.377661 |

## Limiti

- I negativi di training sono reali; i distrattori di valutazione sono invece prodotti non osservati e non negativi certi.
- Validation e test sono già stati consultati in esperimenti precedenti: il risultato è esplorativo.
- Il modello attivo non è stato modificato. Una promozione richiede un vantaggio coerente sulla validation e un nuovo test indipendente.
