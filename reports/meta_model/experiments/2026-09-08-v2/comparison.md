# Confronto meta-modelli

Vincitore validation: `logistic_legacy`.

Base collaborativa e popolarità costruite solo sullo split support. Test non usato per scegliere la variante.
Il test appartiene allo stesso dataset già esaminato in precedenza: non è una validazione esterna.

## Validation

| Variante | nDCG medio warm/full | Log-loss | ROC-AUC | Ammessa |
|---|---:|---:|---:|---|
| current_logistic | 0.3224 | 0.4843 | 0.6619 | True |
| logistic_legacy | 0.3434 | 0.4581 | 0.6716 | True |
| logistic_reliability | 0.2946 | 0.4559 | 0.6750 | True |
| logistic_regularized | 0.2944 | 0.4559 | 0.6751 | True |
| logistic_negative_weight | 0.2940 | 0.4559 | 0.6748 | True |
| logistic_no_user | 0.2881 | 0.4563 | 0.6748 | True |
| gradient_boosting_7 | 0.2632 | 0.4539 | 0.6791 | True |
| gradient_boosting_15 | 0.2721 | 0.4539 | 0.6779 | True |
| pairwise_logistic_0.1 | 0.2361 | 0.4902 | 0.5527 | True |
| pairwise_logistic_1.0 | 0.2949 | 0.4917 | 0.4935 | True |

## Test finale

| Variante | Scenario | Casi | Hit@10 | nDCG@10 |
|---|---|---:|---:|---:|
| current_logistic | cold_start | 300 | 56.67% | 0.3599 |
| current_logistic | full_profile | 129 | 58.14% | 0.3594 |
| current_logistic | warmup | 300 | 58.33% | 0.3677 |
| logistic_legacy | cold_start | 300 | 56.67% | 0.3599 |
| logistic_legacy | full_profile | 129 | 65.12% | 0.4163 |
| logistic_legacy | warmup | 300 | 57.33% | 0.3561 |
| adaptive_fallback | cold_start | 300 | 56.67% | 0.3599 |
| adaptive_fallback | full_profile | 129 | 68.22% | 0.4419 |
| adaptive_fallback | warmup | 300 | 59.33% | 0.3879 |

## Limiti

- Ranking campionato: un positivo reale e 100 distrattori non osservati, che non sono negativi certi.
- Catalogo e embedding restano fissi; il confronto è condizionato al catalogo già selezionato.
- Le varianti sono salvate separatamente. Le spiegazioni logit esistenti sono compatibili con le varianti logistiche, non con il boosting.
- L'aumento di esempi per utente non aumenta il numero di utenti indipendenti.

## Decisione di integrazione

Il candidato resta sperimentale. Il modello attivo non è stato sostituito automaticamente.

| Classificazione test | Attuale | Candidato |
|---|---:|---:|
| roc_auc | 0.6829 | 0.6924 |
| log_loss | 0.4664 | 0.4298 |
| balanced_accuracy | 0.6017 | 0.5449 |
| brier_score | 0.1456 | 0.1334 |

Balanced accuracy misurata alla soglia 0,60. Le probabilità sono calibrate sulla sola partizione dedicata della validation.

| Scenario | Delta nDCG@10 candidato − attuale | IC bootstrap appaiato 95% |
|---|---:|---|
| warmup | -0.0117 | [-0.0181, -0.0059] |
| full_profile | +0.0569 | [+0.0213, +0.0922] |

Gli intervalli descrivono la variabilità degli utenti di questo campione; non misurano l'incertezza fra riaddestramenti.
