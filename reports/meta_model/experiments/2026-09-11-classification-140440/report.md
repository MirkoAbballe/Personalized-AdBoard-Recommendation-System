# Miglioramento della classificazione: esperimento 60k

Candidato selezionato solo sulla validation: **boosting28_leaves7**. Modello attivo invariato.

Otto varianti prefissate; stessi dati reali, support e split. Nessuna valutazione simulata.
Le 12 feature aggiuntive descrivono affidabilità e disponibilità delle evidenze; erano già presenti nella cache.

## Interpretazione operativa

Il candidato è un gradient boosting con 28 feature, 180 iterazioni e un massimo
di 7 foglie per albero, seguito da calibrazione logistica: non è una regressione
logistica equivalente al modello attivo. Migliora AUC e log-loss sia sulla
validation sia sul test storico, ma non tutte le metriche di decisione.

Alla stessa soglia 0,785 aumenta la specificità ma diminuisce il recall.
Alla propria soglia 0,770, scelta sulla validation prima del test, il recall di
test è 79,80% e la balanced accuracy 63,85%, contro 79,50% e 64,01% del riferimento
storico. Il vincolo recall >=80% sulla validation non è garantito sul test.

Il limite principale è il ranking: con sei voti nDCG@10 scende da 0,402336 a
0,259625. Il candidato resta quindi un risultato sperimentale di classificazione,
non una sostituzione consigliata del recommender integrato. Il modello attivo
e la sua soglia operativa 0,725 non sono stati modificati. L'eventuale ricerca
successiva dovrebbe includere un vincolo sul ranking nella selezione validation
e una nuova valutazione indipendente prima di parlare di miglioramento generale.

## Validation di selezione

| Modello | ROC-AUC | Log-loss | BA soglia scelta | Ammissibile |
|---|---:|---:|---:|---|
| current | 0.674997 | 0.457055 | 62.49% | True |
| logistic16_control | 0.674997 | 0.457055 | 62.49% | False |
| logistic28_c0.03 | 0.678661 | 0.454823 | nessuna soglia | False |
| logistic28_c0.1 | 0.678774 | 0.454773 | nessuna soglia | False |
| logistic28_c1.0 | 0.678416 | 0.454746 | nessuna soglia | False |
| boosting16_leaves7 | 0.684486 | 0.453395 | 63.34% | True |
| boosting16_leaves15 | 0.682538 | 0.453930 | 63.04% | True |
| boosting28_leaves7 | 0.685997 | 0.452022 | 63.25% | True |
| boosting28_leaves15 | 0.682794 | 0.453117 | 63.35% | True |

## Test alla soglia comune 0,785

| Modello | Soglia | AUC | Log-loss | Accuracy | BA | Precisione | Recall | Specificità | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 0.785 | 0.695860 | 0.428520 | 74.02% | 64.01% | 87.79% | 79.50% | 48.52% | 83.44% |
| boosting28_leaves7 | 0.785 | 0.705505 | 0.425045 | 72.45% | 64.52% | 88.22% | 76.78% | 52.26% | 82.11% |

## Test alla soglia comune 0,725

| Modello | Soglia | AUC | Log-loss | Accuracy | BA | Precisione | Recall | Specificità | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 0.725 | 0.695860 | 0.428520 | 79.73% | 61.17% | 86.10% | 89.88% | 32.45% | 87.95% |
| boosting28_leaves7 | 0.725 | 0.705505 | 0.425045 | 78.54% | 61.67% | 86.38% | 87.77% | 35.57% | 87.07% |

## Test alle soglie scelte sulla validation

| Modello | Soglia | AUC | Log-loss | Accuracy | BA | Precisione | Recall | Specificità | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 0.785 | 0.695860 | 0.428520 | 74.02% | 64.01% | 87.79% | 79.50% | 48.52% | 83.44% |
| boosting28_leaves7 | 0.770 | 0.705505 | 0.425045 | 74.16% | 63.85% | 87.70% | 79.80% | 47.89% | 83.56% |

## Ranking di test prima della soglia

| Modello | Voti osservati | Hit@10 | nDCG@10 |
|---|---|---:|---:|
| current | cold_start | 52.50% | 0.329746 |
| current | ratings_1 | 52.75% | 0.328828 |
| current | ratings_10 | 52.94% | 0.308671 |
| current | ratings_3 | 54.00% | 0.339133 |
| current | ratings_6 | 62.65% | 0.402336 |
| boosting28_leaves7 | cold_start | 52.50% | 0.329746 |
| boosting28_leaves7 | ratings_1 | 52.25% | 0.331210 |
| boosting28_leaves7 | ratings_10 | 41.18% | 0.245958 |
| boosting28_leaves7 | ratings_3 | 48.25% | 0.308396 |
| boosting28_leaves7 | ratings_6 | 39.76% | 0.259625 |

## Incertezza e limiti

Differenza AUC (candidato - attuale): 0.009645; IC bootstrap 95% [0.0031577738147792606, 0.016478996060850154].
Differenza log-loss: -0.003476; IC 95% [-0.006139870019845448, -0.0008360869341751372].
Validation e test erano già stati consultati: confronto esplorativo, non verifica indipendente. Gli intervalli non correggono questo riuso.
La selezione ottimizza la classificazione; il ranking è un controllo separato e può mostrare compromessi. Nessuna promozione automatica.
