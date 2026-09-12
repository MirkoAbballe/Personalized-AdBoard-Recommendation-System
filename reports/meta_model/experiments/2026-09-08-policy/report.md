# Soglia e warm-up: confronto a modelli fissi

Politica scelta sulla validation: `adaptive_fallback`. Soglia score: 0.635.
Soglia della sola probabilità meta: 0.785 (esperimento distinto dalla soglia della miscela).

Nessun riaddestramento. Il test era già stato esaminato in precedenza: risultati esplorativi.

## Test: classificazione del punteggio finale

| Sistema | Soglia | Balanced accuracy | Precisione | Recall | Specificità | Quota ammessi |
|---|---:|---:|---:|---:|---:|---:|
| current_at_060 | 0.600 | 58.69% | 85.28% | 88.51% | 28.86% | 85.44% |
| selected | 0.635 | 58.07% | 85.21% | 84.15% | 31.98% | 81.30% |
| adaptive_fallback | 0.635 | 58.07% | 85.21% | 84.15% | 31.98% | 81.30% |

## Test: ranking prima della soglia

| Sistema | Voti osservati | Utenti | Hit@10 | nDCG@10 |
|---|---|---:|---:|---:|
| current_at_060 | cold_start | 400 | 56.00% | 0.3559 |
| current_at_060 | ratings_1 | 400 | 56.00% | 0.3565 |
| current_at_060 | ratings_10 | 51 | 54.90% | 0.3158 |
| current_at_060 | ratings_3 | 400 | 57.50% | 0.3624 |
| current_at_060 | ratings_6 | 166 | 60.24% | 0.3649 |
| selected | cold_start | 400 | 56.00% | 0.3559 |
| selected | ratings_1 | 400 | 56.00% | 0.3577 |
| selected | ratings_10 | 51 | 70.59% | 0.4385 |
| selected | ratings_3 | 400 | 59.00% | 0.3859 |
| selected | ratings_6 | 166 | 70.48% | 0.4562 |
| adaptive_fallback | cold_start | 400 | 56.00% | 0.3559 |
| adaptive_fallback | ratings_1 | 400 | 56.00% | 0.3577 |
| adaptive_fallback | ratings_10 | 51 | 70.59% | 0.4385 |
| adaptive_fallback | ratings_3 | 400 | 59.00% | 0.3859 |
| adaptive_fallback | ratings_6 | 166 | 70.48% | 0.4562 |

## Sola probabilità meta: effetto della soglia

| Variante | Soglia | Balanced accuracy | Precisione | Recall | Specificità |
|---|---:|---:|---:|---:|---:|
| current_at_060 | 0.600 | 60.17% | 85.70% | 91.32% | 29.02% |
| new_at_060 | 0.600 | 54.49% | 83.68% | 97.59% | 11.39% |
| new_at_validation_threshold | 0.785 | 63.79% | 87.63% | 80.47% | 47.11% |

## Ricerca sulla validation

| Politica | nDCG medio | Soglia | Ammissibile |
|---|---:|---:|---|
| adaptive_fallback | 0.409358 | 0.635 | True |
| transition_6_10_0.25 | 0.407359 | 0.655 | True |
| transition_3_10_0.25 | 0.405537 | 0.640 | True |
| transition_3_6_0.25 | 0.405402 | 0.655 | True |
| transition_0_10_0.25 | 0.405221 | 0.660 | True |
| transition_0_6_0.25 | 0.404558 | 0.660 | True |
| transition_6_10_0.5 | 0.404427 | 0.655 | True |
| transition_0_3_0.25 | 0.403550 | 0.675 | True |
| transition_3_10_0.5 | 0.402414 | 0.655 | True |
| transition_0_10_0.5 | 0.400960 | 0.670 | True |
| transition_3_6_0.5 | 0.400494 | 0.665 | True |
| transition_0_6_0.5 | 0.398642 | 0.680 | True |
| transition_0_3_0.5 | 0.395948 | 0.695 | True |
| transition_6_10_0.75 | 0.392412 | 0.635 | True |
| transition_3_10_0.75 | 0.390014 | 0.665 | True |
| transition_0_10_0.75 | 0.387161 | 0.680 | True |
| transition_3_6_0.75 | 0.383176 | 0.665 | True |
| transition_0_6_0.75 | 0.380378 | 0.695 | True |
| transition_6_10_1.0 | 0.380285 | 0.655 | True |
| transition_3_10_1.0 | 0.377006 | 0.655 | True |
| transition_0_3_0.75 | 0.374394 | 0.705 | False |
| transition_0_10_1.0 | 0.373312 | 0.685 | True |
| transition_3_6_1.0 | 0.369540 | 0.665 | True |
| transition_0_6_1.0 | 0.364994 | 0.700 | True |
| transition_0_3_1.0 | 0.355589 | 0.710 | False |
| new_standard | 0.354924 | 0.700 | False |
| current | 0.340472 | 0.650 | True |

## Interpretazione

Criterio di integrazione: ranking=False, classificazione=False.
La ricerca di soglia massimizza la balanced accuracy con recall almeno 80% e precisione almeno pari al sistema attuale sulla validation.
Il criterio di ranking usa la media fra scenari 1/3/6/10 voti, pesati ugualmente; ciascuno scenario può avere un numero diverso di utenti.
Il JSON riporta anche ranking dopo la soglia, numero medio di ammessi e pool vuoti: quantità misurate su pool da 101 candidati, non sul catalogo intero.
Le miscele con il fallback sono score, non probabilità calibrate. I distrattori non osservati non sono rating negativi certi.
Il valore 0,785 riguarda la sola probabilità del nuovo meta-modello: non va applicato indiscriminatamente allo score ibrido attuale.
Gli artefatti sono salvati separatamente; la procedura non modifica automaticamente il modello dell'app.
