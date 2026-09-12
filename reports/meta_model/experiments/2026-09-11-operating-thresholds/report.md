# Confronto delle soglie operative: sola validation

Modello dell'app, calibrazione e soglia attiva invariati. Nessun riaddestramento e nessun nuovo accesso al test.
Validation senza utenti di calibrazione: 2680 casi; 432 con almeno sei voti (353 positivi, 79 negativi).

## Classificazione: profili con almeno sei voti

| Soglia | Precisione | Recall positivi | Specificità | BA | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 60.0% | 83.95% | 96.32% | 17.72% | 57.02% | 340 | 65 | 14 | 13 |
| 65.0% | 84.75% | 92.92% | 25.32% | 59.12% | 328 | 59 | 20 | 25 |
| 70.0% | 86.39% | 88.10% | 37.97% | 63.04% | 311 | 49 | 30 | 42 |
| 72.5% | 87.21% | 84.99% | 44.30% | 64.64% | 300 | 44 | 35 | 53 |
| 75.0% | 87.97% | 78.75% | 51.90% | 65.33% | 278 | 38 | 41 | 75 |
| 77.5% | 89.12% | 71.95% | 60.76% | 66.36% | 254 | 31 | 48 | 99 |
| 78.5% | 89.67% | 68.84% | 64.56% | 66.70% | 243 | 28 | 51 | 110 |
| 80.0% | 90.20% | 65.16% | 68.35% | 66.76% | 230 | 25 | 54 | 123 |
| 82.5% | 91.54% | 52.12% | 78.48% | 65.30% | 184 | 17 | 62 | 169 |
| 85.0% | 93.48% | 36.54% | 88.61% | 62.58% | 129 | 9 | 70 | 224 |

## Pool di candidati: soglia solo da sei voti

| Soglia full | Voti osservati | Casi | Ammessi medi /101 | Pool vuoti | Meno di 10 ammessi | Target positivo ammesso | Hit@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 60.0% | cold_start | 400 | 62.66 | 0.00% | 0.00% | 91.25% | 55.25% | 0.318224 |
| 60.0% | ratings_1 | 400 | 68.06 | 0.00% | 0.00% | 94.50% | 54.50% | 0.314849 |
| 60.0% | ratings_10 | 50 | 94.26 | 0.00% | 0.00% | 98.00% | 64.00% | 0.365591 |
| 60.0% | ratings_3 | 400 | 86.48 | 0.00% | 0.00% | 96.25% | 54.75% | 0.317622 |
| 60.0% | ratings_6 | 173 | 88.39 | 2.31% | 4.05% | 94.22% | 58.38% | 0.369357 |
| 65.0% | cold_start | 400 | 62.66 | 0.00% | 0.00% | 91.25% | 55.25% | 0.318224 |
| 65.0% | ratings_1 | 400 | 68.06 | 0.00% | 0.00% | 94.50% | 54.50% | 0.314849 |
| 65.0% | ratings_10 | 50 | 86.92 | 0.00% | 2.00% | 96.00% | 64.00% | 0.365591 |
| 65.0% | ratings_3 | 400 | 86.48 | 0.00% | 0.00% | 96.25% | 54.75% | 0.317622 |
| 65.0% | ratings_6 | 173 | 79.29 | 4.05% | 5.78% | 90.75% | 58.38% | 0.369357 |
| 70.0% | cold_start | 400 | 62.66 | 0.00% | 0.00% | 91.25% | 55.25% | 0.318224 |
| 70.0% | ratings_1 | 400 | 68.06 | 0.00% | 0.00% | 94.50% | 54.50% | 0.314849 |
| 70.0% | ratings_10 | 50 | 71.34 | 2.00% | 4.00% | 94.00% | 64.00% | 0.365591 |
| 70.0% | ratings_3 | 400 | 86.48 | 0.00% | 0.00% | 96.25% | 54.75% | 0.317622 |
| 70.0% | ratings_6 | 173 | 65.30 | 6.94% | 12.72% | 82.66% | 56.07% | 0.362092 |
| 72.5% | cold_start | 400 | 62.66 | 0.00% | 0.00% | 91.25% | 55.25% | 0.318224 |
| 72.5% | ratings_1 | 400 | 68.06 | 0.00% | 0.00% | 94.50% | 54.50% | 0.314849 |
| 72.5% | ratings_10 | 50 | 61.74 | 2.00% | 8.00% | 92.00% | 64.00% | 0.365591 |
| 72.5% | ratings_3 | 400 | 86.48 | 0.00% | 0.00% | 96.25% | 54.75% | 0.317622 |
| 72.5% | ratings_6 | 173 | 56.37 | 9.25% | 16.18% | 76.88% | 54.91% | 0.358107 |
| 75.0% | cold_start | 400 | 62.66 | 0.00% | 0.00% | 91.25% | 55.25% | 0.318224 |
| 75.0% | ratings_1 | 400 | 68.06 | 0.00% | 0.00% | 94.50% | 54.50% | 0.314849 |
| 75.0% | ratings_10 | 50 | 49.00 | 6.00% | 10.00% | 88.00% | 64.00% | 0.365591 |
| 75.0% | ratings_3 | 400 | 86.48 | 0.00% | 0.00% | 96.25% | 54.75% | 0.317622 |
| 75.0% | ratings_6 | 173 | 45.65 | 12.72% | 23.70% | 72.25% | 53.18% | 0.348527 |
| 77.5% | cold_start | 400 | 62.66 | 0.00% | 0.00% | 91.25% | 55.25% | 0.318224 |
| 77.5% | ratings_1 | 400 | 68.06 | 0.00% | 0.00% | 94.50% | 54.50% | 0.314849 |
| 77.5% | ratings_10 | 50 | 32.24 | 8.00% | 24.00% | 74.00% | 60.00% | 0.344359 |
| 77.5% | ratings_3 | 400 | 86.48 | 0.00% | 0.00% | 96.25% | 54.75% | 0.317622 |
| 77.5% | ratings_6 | 173 | 33.08 | 16.76% | 35.26% | 66.47% | 52.02% | 0.344111 |
| 78.5% | cold_start | 400 | 62.66 | 0.00% | 0.00% | 91.25% | 55.25% | 0.318224 |
| 78.5% | ratings_1 | 400 | 68.06 | 0.00% | 0.00% | 94.50% | 54.50% | 0.314849 |
| 78.5% | ratings_10 | 50 | 26.56 | 8.00% | 28.00% | 70.00% | 60.00% | 0.344359 |
| 78.5% | ratings_3 | 400 | 86.48 | 0.00% | 0.00% | 96.25% | 54.75% | 0.317622 |
| 78.5% | ratings_6 | 173 | 28.79 | 19.65% | 39.31% | 63.58% | 49.71% | 0.331037 |
| 80.0% | cold_start | 400 | 62.66 | 0.00% | 0.00% | 91.25% | 55.25% | 0.318224 |
| 80.0% | ratings_1 | 400 | 68.06 | 0.00% | 0.00% | 94.50% | 54.50% | 0.314849 |
| 80.0% | ratings_10 | 50 | 20.30 | 16.00% | 42.00% | 60.00% | 52.00% | 0.309609 |
| 80.0% | ratings_3 | 400 | 86.48 | 0.00% | 0.00% | 96.25% | 54.75% | 0.317622 |
| 80.0% | ratings_6 | 173 | 23.07 | 26.01% | 47.40% | 54.91% | 45.09% | 0.307972 |
| 82.5% | cold_start | 400 | 62.66 | 0.00% | 0.00% | 91.25% | 55.25% | 0.318224 |
| 82.5% | ratings_1 | 400 | 68.06 | 0.00% | 0.00% | 94.50% | 54.50% | 0.314849 |
| 82.5% | ratings_10 | 50 | 10.52 | 30.00% | 66.00% | 42.00% | 42.00% | 0.272418 |
| 82.5% | ratings_3 | 400 | 86.48 | 0.00% | 0.00% | 96.25% | 54.75% | 0.317622 |
| 82.5% | ratings_6 | 173 | 12.54 | 35.84% | 60.69% | 43.35% | 39.88% | 0.282542 |
| 85.0% | cold_start | 400 | 62.66 | 0.00% | 0.00% | 91.25% | 55.25% | 0.318224 |
| 85.0% | ratings_1 | 400 | 68.06 | 0.00% | 0.00% | 94.50% | 54.50% | 0.314849 |
| 85.0% | ratings_10 | 50 | 4.06 | 48.00% | 84.00% | 28.00% | 28.00% | 0.197608 |
| 85.0% | ratings_3 | 400 | 86.48 | 0.00% | 0.00% | 96.25% | 54.75% | 0.317622 |
| 85.0% | ratings_6 | 173 | 5.03 | 52.60% | 76.88% | 29.48% | 27.75% | 0.204125 |

## Probabilità meta su tutti i profili (confronto con il vecchio tuning)

Questa tabella NON rappresenta la politica dell'app nei profili con meno di sei voti.

| Soglia | Precisione | Recall | Specificità | BA |
|---|---:|---:|---:|---:|
| 60.0% | 82.03% | 98.38% | 10.04% | 54.21% |
| 65.0% | 82.84% | 96.72% | 16.41% | 56.56% |
| 70.0% | 83.75% | 93.20% | 24.52% | 58.86% |
| 72.5% | 84.29% | 90.80% | 29.34% | 60.07% |
| 75.0% | 84.66% | 87.33% | 33.98% | 60.65% |
| 77.5% | 85.39% | 83.02% | 40.73% | 61.88% |
| 78.5% | 85.81% | 80.57% | 44.40% | 62.49% |
| 80.0% | 86.28% | 76.18% | 49.42% | 62.80% |
| 82.5% | 87.33% | 63.74% | 61.39% | 62.56% |
| 85.0% | 88.10% | 50.32% | 71.62% | 60.97% |

## Interpretazione e limiti

- Cambiare la soglia non modifica probabilità, ROC-AUC, log-loss o ordine del ranking prima del filtro.
- Le metriche di classificazione principale usano solo profili con almeno sei voti: è il gruppo a cui l'app applica 0,785.
- Nei profili cold-start/warm-up restano score e soglia originali; gli stessi pool producono gli stessi risultati per ogni soglia full.
- I pool non sono l'intero catalogo: ogni caso ha un positivo reale e 100 distrattori di gradimento ignoto. Nessuna precisione viene calcolata etichettando i distrattori come negativi.
- Uno stesso utente può comparire nei vari scenari; non sommare i casi come utenti indipendenti.
- I benchmark storici non garantiscono la stessa copertura sui profili locali: numero di stelle e disponibilità di evidenze possono differire.
- Nessun cambiamento automatico a modelli, soglie operative o dati utente.
