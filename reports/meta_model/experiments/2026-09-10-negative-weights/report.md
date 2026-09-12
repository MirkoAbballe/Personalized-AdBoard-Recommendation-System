# Peso maggiore ai negativi: regressione logistica 60k

Selezione solo validation: **current**. Modello dell'app e soglia invariati.
114.059 esempi: 89.621 positivi, 24.438 negativi. Nessun ricampionamento o rating sintetico.
Il peso per utente preesistente viene moltiplicato per il fattore negativo; somma dei pesi mantenuta costante.
Calibrazione separata mantenuta; stesso support, feature, utenti, target e pool di ranking.

## Test a soglia comune 0,785 (probabilità meta calibrata)

| Modello | AUC | Log-loss | BA | Precisione | Recall positivi | Specificità |
|---|---:|---:|---:|---:|---:|---:|
| current | 0.695860 | 0.428520 | 64.01% | 87.79% | 79.50% | 48.52% |
| control_retrained | 0.695860 | 0.428520 | 64.01% | 87.79% | 79.50% | 48.52% |
| negative_x1_5 | 0.696066 | 0.428472 | 64.13% | 87.85% | 79.43% | 48.83% |
| negative_x2 | 0.696138 | 0.428431 | 64.07% | 87.82% | 79.46% | 48.67% |
| negative_x3 | 0.696593 | 0.428367 | 64.04% | 87.80% | 79.56% | 48.52% |
| negative_balanced | 0.696793 | 0.428326 | 63.99% | 87.79% | 79.46% | 48.52% |

## Test con soglia scelta separatamente sulla validation

| Modello | Soglia | BA | Precisione | Recall positivi | Specificità | TN / FP / FN |
|---|---:|---:|---:|---:|---:|---|
| current | 0.785 | 64.01% | 87.79% | 79.50% | 48.52% | 311 / 330 / 612 |
| control_retrained | 0.785 | 64.01% | 87.79% | 79.50% | 48.52% | 311 / 330 / 612 |
| negative_x1_5 | 0.785 | 64.13% | 87.85% | 79.43% | 48.83% | 313 / 328 / 614 |
| negative_x3 | 0.785 | 64.04% | 87.80% | 79.56% | 48.52% | 311 / 330 / 610 |

## Ranking test prima della soglia

| Modello | Profilo | Casi | Hit@10 | nDCG@10 |
|---|---|---:|---:|---:|
| current | cold_start | 400 | 52.50% | 0.329746 |
| current | ratings_1 | 400 | 52.75% | 0.328828 |
| current | ratings_10 | 51 | 52.94% | 0.308671 |
| current | ratings_3 | 400 | 54.00% | 0.339133 |
| current | ratings_6 | 166 | 62.65% | 0.402336 |
| control_retrained | cold_start | 400 | 52.50% | 0.329746 |
| control_retrained | ratings_1 | 400 | 52.75% | 0.328828 |
| control_retrained | ratings_10 | 51 | 52.94% | 0.308671 |
| control_retrained | ratings_3 | 400 | 54.00% | 0.339133 |
| control_retrained | ratings_6 | 166 | 62.65% | 0.402336 |
| negative_x1_5 | cold_start | 400 | 52.50% | 0.329746 |
| negative_x1_5 | ratings_1 | 400 | 52.75% | 0.328828 |
| negative_x1_5 | ratings_10 | 51 | 52.94% | 0.310238 |
| negative_x1_5 | ratings_3 | 400 | 54.00% | 0.339246 |
| negative_x1_5 | ratings_6 | 166 | 62.65% | 0.398063 |
| negative_x2 | cold_start | 400 | 52.50% | 0.329746 |
| negative_x2 | ratings_1 | 400 | 52.75% | 0.328873 |
| negative_x2 | ratings_10 | 51 | 52.94% | 0.309539 |
| negative_x2 | ratings_3 | 400 | 54.00% | 0.339282 |
| negative_x2 | ratings_6 | 166 | 63.25% | 0.397163 |
| negative_x3 | cold_start | 400 | 52.50% | 0.329746 |
| negative_x3 | ratings_1 | 400 | 52.75% | 0.328873 |
| negative_x3 | ratings_10 | 51 | 52.94% | 0.311447 |
| negative_x3 | ratings_3 | 400 | 53.75% | 0.338938 |
| negative_x3 | ratings_6 | 166 | 62.65% | 0.396257 |
| negative_balanced | cold_start | 400 | 52.50% | 0.329746 |
| negative_balanced | ratings_1 | 400 | 52.75% | 0.328873 |
| negative_balanced | ratings_10 | 51 | 52.94% | 0.309987 |
| negative_balanced | ratings_3 | 400 | 53.75% | 0.339155 |
| negative_balanced | ratings_6 | 166 | 63.25% | 0.397999 |

## Protocollo e limiti

- Il controllo riaddestrato riproduce le probabilità del modello attivo entro 1e-9.
- Nessuna pesatura su calibrazione, validation o test. Le soglie si riferiscono alla probabilità meta, non alla miscela di warm-up.
- Selezione: BA validation massima con recall >=80% e precisione >= riferimento; loss non peggiore di 0,005 e nessuno scenario nDCG peggiore di 0,005.
- Tutte le varianti e soglie sono congelate prima del test. Nessuna riselezione sui risultati test.
- Test già consultato in precedenza: confronto esplorativo, non prova finale indipendente.
- Ranking su un positivo reale e 100 distrattori non osservati; gli ultimi non sono negativi certi.
- Artefatti sperimentali: non installati. Fonte, hash, pesi effettivi, calibrazione e dettagli validation in report.json.
