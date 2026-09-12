# Training con campionamento 60% positivi / 40% negativi

Selezione solo validation: **current**. Modello dell'app e soglia invariati.
Campione usato: 61,095 esempi, 36,657 positivi, 24,438 negativi; 20,228 utenti.
Esclusi solo da questo training 52,964 target positivi; nessun rating cancellato dagli archivi o dai profili. Nessun dato sintetico.
Pesi inversi al numero di target per utente ricalcolati; nessun moltiplicatore di classe. Peso effettivo dei negativi: 33.36%.

## Test a soglia comune 0,785 (probabilità meta calibrata)

| Modello | AUC | Log-loss | BA | Precisione | Recall positivi | Specificità |
|---|---:|---:|---:|---:|---:|---:|
| current | 0.695860 | 0.428520 | 64.01% | 87.79% | 79.50% | 48.52% |
| control_retrained | 0.695860 | 0.428520 | 64.01% | 87.79% | 79.50% | 48.52% |
| undersample_60_40 | 0.697117 | 0.429146 | 64.36% | 87.91% | 79.90% | 48.83% |

## Test con soglia scelta separatamente sulla validation

| Modello | Soglia | BA | Precisione | Recall positivi | Specificità | TN / FP / FN |
|---|---:|---:|---:|---:|---:|---|
| current | 0.785 | 64.01% | 87.79% | 79.50% | 48.52% | 311 / 330 / 612 |
| control_retrained | 0.785 | 64.01% | 87.79% | 79.50% | 48.52% | 311 / 330 / 612 |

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
| undersample_60_40 | cold_start | 400 | 52.50% | 0.329746 |
| undersample_60_40 | ratings_1 | 400 | 52.75% | 0.328828 |
| undersample_60_40 | ratings_10 | 51 | 52.94% | 0.327338 |
| undersample_60_40 | ratings_3 | 400 | 54.00% | 0.339261 |
| undersample_60_40 | ratings_6 | 166 | 62.65% | 0.403915 |

## Validation di selezione

| Modello | AUC | Log-loss | BA alla soglia scelta | Soglia | Ammissibile |
|---|---:|---:|---:|---:|---|
| current | 0.674997 | 0.457055 | 62.49% | 0.785 | True |
| control_retrained | 0.674997 | 0.457055 | 62.49% | 0.785 | True |
| undersample_60_40 | 0.673534 | 0.457939 | nessuna soglia ammissibile | -- | False |

## Protocollo e limiti

- Il controllo riaddestrato riproduce le probabilità del modello attivo entro 1e-9.
- Nessuna pesatura su calibrazione, validation o test. Le soglie si riferiscono alla probabilità meta, non alla miscela di warm-up.
- Selezione: BA validation massima con recall >=80% e precisione >= riferimento; loss non peggiore di 0,005 e nessuno scenario nDCG peggiore di 0,005.
- Tutte le varianti e soglie sono congelate prima del test. Nessuna riselezione sui risultati test.
- Test già consultato in precedenza: confronto esplorativo, non prova finale indipendente.
- Ranking su un positivo reale e 100 distrattori non osservati; gli ultimi non sono negativi certi.
- Artefatti sperimentali: non installati. Fonte, hash, pesi effettivi, calibrazione e dettagli validation in report.json.
