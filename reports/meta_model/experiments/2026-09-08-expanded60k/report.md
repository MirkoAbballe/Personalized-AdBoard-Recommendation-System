# Training su 60.000 utenti, cap 20

Regressione logistica standardizzata, 16 feature originali. Modello esportato separatamente; app invariata.
Training: 114,059 esempi, 89,621 positivi, 24,438 negativi.
Soglia scelta sulla validation: 0.785. Il test è lo stesso benchmark già esaminato: confronto esplorativo.

## Classificazione test a soglia comune 0,60

| Modello | ROC-AUC | Log-loss | Balanced accuracy | Precisione | Recall |
|---|---:|---:|---:|---:|---:|
| active_30000 | 0.6829 | 0.4664 | 60.17% | 85.70% | 91.32% |
| previous_candidate_30000 | 0.6924 | 0.4298 | 54.49% | 83.68% | 97.59% |
| expanded_60000 | 0.6959 | 0.4285 | 54.79% | 83.78% | 97.42% |

Con soglia validation 0.785: balanced accuracy 64.01%, precisione 87.79%, recall 79.50%, specificità 48.52%.
La soglia riguarda la probabilità meta, non lo score finale miscelato nel warm-up.

## Ranking test prima della soglia

| Modello | Scenario | Utenti | Hit@10 | nDCG@10 |
|---|---|---:|---:|---:|
| active_30000 | cold_start | 400 | 56.00% | 0.3559 |
| active_30000 | ratings_1 | 400 | 56.00% | 0.3565 |
| active_30000 | ratings_10 | 51 | 54.90% | 0.3158 |
| active_30000 | ratings_3 | 400 | 57.50% | 0.3624 |
| active_30000 | ratings_6 | 166 | 60.24% | 0.3649 |
| previous_candidate_30000 | cold_start | 400 | 56.00% | 0.3559 |
| previous_candidate_30000 | ratings_1 | 400 | 54.00% | 0.3452 |
| previous_candidate_30000 | ratings_10 | 51 | 58.82% | 0.3516 |
| previous_candidate_30000 | ratings_3 | 400 | 56.00% | 0.3497 |
| previous_candidate_30000 | ratings_6 | 166 | 68.07% | 0.4255 |
| expanded_60000 | cold_start | 400 | 52.50% | 0.3297 |
| expanded_60000 | ratings_1 | 400 | 52.75% | 0.3288 |
| expanded_60000 | ratings_10 | 51 | 52.94% | 0.3087 |
| expanded_60000 | ratings_3 | 400 | 54.00% | 0.3391 |
| expanded_60000 | ratings_6 | 166 | 62.65% | 0.4023 |
| fallback_30000 | cold_start | 400 | 56.00% | 0.3559 |
| fallback_30000 | ratings_1 | 400 | 56.00% | 0.3577 |
| fallback_30000 | ratings_10 | 51 | 70.59% | 0.4385 |
| fallback_30000 | ratings_3 | 400 | 59.00% | 0.3859 |
| fallback_30000 | ratings_6 | 166 | 70.48% | 0.4562 |
| fallback_60000 | cold_start | 400 | 52.50% | 0.3297 |
| fallback_60000 | ratings_1 | 400 | 52.75% | 0.3329 |
| fallback_60000 | ratings_10 | 51 | 68.63% | 0.4391 |
| fallback_60000 | ratings_3 | 400 | 58.25% | 0.3732 |
| fallback_60000 | ratings_6 | 166 | 68.07% | 0.4440 |

## Integrità del confronto

- Tutti i rating originari sono conservati nell'export; nessun utente cambia split.
- Train/support sono ampliati; gli storici validation/test del benchmark rimangono quelli originari.
- Le etichette, la lunghezza dei profili, gli utenti e l'ordinamento dei pool sono verificati contro le cache precedenti.
- Similarità collaborative e popolarità usano esclusivamente il support della rispettiva configurazione.
- Gli utenti validation/test aggiunti nel campione ampliato non sono usati in questo confronto.
- 30% della validation originaria è riservato alla calibrazione; il resto alla scelta della soglia.
- Algoritmo, pesi per utente e numero di feature seguono il precedente candidato a 30.000 utenti; coefficienti e calibrazione vengono riappresi: il confronto misura l'effetto dell'espansione dei dati e del support.
- La quota di negativi negli esempi non coincide con quella nei rating storici complessivi.
- Nessuna installazione automatica: il nuovo meta-modello richiede input coerenti con la base collaborativa e la popolarità con cui è stato valutato.
