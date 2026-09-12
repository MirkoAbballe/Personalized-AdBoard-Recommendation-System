# Confronto meta-modelli

Vincitore validation: `logistic_legacy`.

Base collaborativa e popolarità costruite solo sullo split support. Test non usato per scegliere la variante.
Il test appartiene allo stesso dataset già esaminato in precedenza: non è una validazione esterna.

## Validation

| Variante | nDCG medio warm/full | Log-loss | ROC-AUC | Ammessa |
|---|---:|---:|---:|---|
| current_logistic | 0.2956 | 0.4843 | 0.6619 | True |
| logistic_legacy | 0.3324 | 0.4581 | 0.6716 | True |
| logistic_reliability | 0.2601 | 0.4559 | 0.6750 | True |
| logistic_regularized | 0.2604 | 0.4559 | 0.6751 | True |
| logistic_negative_weight | 0.2643 | 0.4559 | 0.6748 | True |
| logistic_no_user | 0.2562 | 0.4563 | 0.6748 | True |
| gradient_boosting_7 | 0.2415 | 0.4539 | 0.6791 | True |
| gradient_boosting_15 | 0.2646 | 0.4539 | 0.6779 | True |
| pairwise_logistic_0.1 | 0.2680 | 0.4914 | 0.5592 | True |
| pairwise_logistic_1.0 | 0.2934 | 0.4925 | 0.5087 | True |

## Test finale

| Variante | Scenario | Casi | Hit@10 | nDCG@10 |
|---|---|---:|---:|---:|
| current_logistic | cold_start | 300 | 48.67% | 0.3043 |
| current_logistic | full_profile | 129 | 54.26% | 0.3497 |
| current_logistic | warmup | 300 | 53.33% | 0.3315 |
| logistic_legacy | cold_start | 300 | 48.67% | 0.3043 |
| logistic_legacy | full_profile | 129 | 63.57% | 0.4258 |
| logistic_legacy | warmup | 300 | 49.33% | 0.3075 |
| adaptive_fallback | cold_start | 300 | 48.67% | 0.3043 |
| adaptive_fallback | full_profile | 129 | 68.22% | 0.4455 |
| adaptive_fallback | warmup | 300 | 55.67% | 0.3595 |

## Limiti

- Ranking campionato: un positivo reale e 100 distrattori non osservati, che non sono negativi certi.
- Catalogo e embedding restano fissi; il confronto è condizionato al catalogo già selezionato.
- Le varianti sono salvate separatamente. Le spiegazioni logit esistenti sono compatibili con le varianti logistiche, non con il boosting.
- L'aumento di esempi per utente non aumenta il numero di utenti indipendenti.
