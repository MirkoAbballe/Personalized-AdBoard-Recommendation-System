# Meta-modello con correzione della baseline adattiva

Selezionato sulla validation: `zero_correction`. Soglia probabilità: 0.770.
Regressione logistica con offset, 16 feature standardizzate, quattro regolarizzazioni e tre intensità; controllo senza correzione.
Training e support 30k congelati. Calibrazione su utenti validation separati. App e modello attivo invariati.
Il test è già stato esaminato: risultati esplorativi, non una conferma indipendente.

## Validation

| Candidato | nDCG medio | Log-loss | Brier |
|---|---:|---:|---:|
| zero_correction | 0.409358 | 0.486106 | 0.154825 |
| residual_l2_0.01_strength_0.25 | 0.400374 | 0.472817 | 0.150355 |
| residual_l2_0.01_strength_0.5 | 0.388472 | 0.463770 | 0.146866 |
| residual_l2_0.01_strength_1.0 | 0.367334 | 0.458912 | 0.144765 |
| residual_l2_0.1_strength_0.25 | 0.406548 | 0.475612 | 0.151374 |
| residual_l2_0.1_strength_0.5 | 0.396455 | 0.467200 | 0.148196 |
| residual_l2_0.1_strength_1.0 | 0.394236 | 0.460788 | 0.145507 |
| residual_l2_1.0_strength_0.25 | 0.409259 | 0.482373 | 0.153686 |
| residual_l2_1.0_strength_0.5 | 0.406871 | 0.478419 | 0.152374 |
| residual_l2_1.0_strength_1.0 | 0.392892 | 0.471281 | 0.149788 |
| residual_l2_10.0_strength_0.25 | 0.408252 | 0.485619 | 0.154683 |
| residual_l2_10.0_strength_0.5 | 0.407650 | 0.485121 | 0.154536 |
| residual_l2_10.0_strength_1.0 | 0.407884 | 0.484096 | 0.154227 |

## Test: ranking prima della soglia

| Variante | Voti | Utenti | nDCG@10 |
|---|---|---:|---:|
| zero_correction | cold_start | 400 | 0.355938 |
| zero_correction | ratings_1 | 400 | 0.357665 |
| zero_correction | ratings_10 | 51 | 0.438471 |
| zero_correction | ratings_3 | 400 | 0.385935 |
| zero_correction | ratings_6 | 166 | 0.456173 |
| selected | cold_start | 400 | 0.355938 |
| selected | ratings_1 | 400 | 0.357665 |
| selected | ratings_10 | 51 | 0.438471 |
| selected | ratings_3 | 400 | 0.385935 |
| selected | ratings_6 | 166 | 0.456173 |

## Test: classificazione

| Variante | Soglia | AUC | Log-loss | BA | Precisione | Recall |
|---|---:|---:|---:|---:|---:|---:|
| zero_correction | 0.770 | 0.6344 | 0.4521 | 58.05% | 85.21% | 84.12% |
| selected | 0.770 | 0.6344 | 0.4521 | 58.05% | 85.21% | 84.12% |

No residual correction met validation criteria; retain fallback ordering

Il controllo senza correzione ha una calibrazione supervisionata monotona: conserva il ranking del fallback ma non il suo valore numerico né la sua soglia.
Non applicare questo JSON al loader logistico attuale: richiede offset adattivo e input support-only coerenti. Non aggiungere un secondo warm-up.
La correzione è appresa con log-loss sui rating reali; NDCG seleziona la configurazione, non è la funzione ottimizzata dal training.
Pool da 101 candidati con un positivo noto: i distrattori non osservati non sono etichette negative per l'addestramento.
