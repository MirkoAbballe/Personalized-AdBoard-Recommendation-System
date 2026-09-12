# Valutazione Top-10 e Top-50 del reranker integrato

Il modello e il peso sono quelli già selezionati sulla validation; non è stata effettuata una nuova selezione sulla Top-50.

## Validation Top-10 prima della soglia

| Profilo | Hit@10 corrente | Hit@10 LambdaRank | nDCG@10 corrente | nDCG@10 LambdaRank |
|---|---:|---:|---:|---:|
| ratings_6 | 58.38% | 72.25% | 0.369357 | 0.430794 |
| ratings_10 | 64.00% | 72.00% | 0.365591 | 0.451800 |

## Validation Top-10 dopo la soglia

| Profilo | Hit@10 corrente | Hit@10 LambdaRank | nDCG@10 corrente | nDCG@10 LambdaRank |
|---|---:|---:|---:|---:|
| ratings_6 | 54.91% | 61.85% | 0.358107 | 0.392191 |
| ratings_10 | 64.00% | 70.00% | 0.365591 | 0.445779 |

## Validation Top-50 prima della soglia

| Profilo | Hit@50 corrente | Hit@50 LambdaRank | nDCG@50 corrente | nDCG@50 LambdaRank |
|---|---:|---:|---:|---:|
| ratings_6 | 89.60% | 98.27% | 0.440636 | 0.488191 |
| ratings_10 | 94.00% | 98.00% | 0.433311 | 0.511589 |

## Validation Top-50 dopo la soglia

| Profilo | Hit@50 corrente | Hit@50 LambdaRank | nDCG@50 corrente | nDCG@50 LambdaRank |
|---|---:|---:|---:|---:|
| ratings_6 | 73.41% | 75.14% | 0.401751 | 0.422372 |
| ratings_10 | 88.00% | 90.00% | 0.418975 | 0.491618 |

## Test Top-10 prima della soglia

| Profilo | Hit@10 corrente | Hit@10 LambdaRank | nDCG@10 corrente | nDCG@10 LambdaRank |
|---|---:|---:|---:|---:|
| ratings_6 | 62.65% | 72.89% | 0.402336 | 0.442409 |
| ratings_10 | 52.94% | 60.78% | 0.308671 | 0.373329 |

## Test Top-10 dopo la soglia

| Profilo | Hit@10 corrente | Hit@10 LambdaRank | nDCG@10 corrente | nDCG@10 LambdaRank |
|---|---:|---:|---:|---:|
| ratings_6 | 57.83% | 62.65% | 0.377618 | 0.392254 |
| ratings_10 | 45.10% | 49.02% | 0.270675 | 0.308025 |

## Test Top-50 prima della soglia

| Profilo | Hit@50 corrente | Hit@50 LambdaRank | nDCG@50 corrente | nDCG@50 LambdaRank |
|---|---:|---:|---:|---:|
| ratings_6 | 89.16% | 100.00% | 0.463577 | 0.504612 |
| ratings_10 | 80.39% | 100.00% | 0.372579 | 0.464931 |

## Test Top-50 dopo la soglia

| Profilo | Hit@50 corrente | Hit@50 LambdaRank | nDCG@50 corrente | nDCG@50 LambdaRank |
|---|---:|---:|---:|---:|
| ratings_6 | 74.10% | 77.11% | 0.416311 | 0.426397 |
| ratings_10 | 62.75% | 70.59% | 0.313292 | 0.360527 |

## Bootstrap appaiato sul test Top-50

| Fase | Profilo | Δ Hit@50 (IC 95%) | Δ nDCG@50 (IC 95%) |
|---|---|---:|---:|
| Prima della soglia | ratings_6 | +10,84 pp `[+6,63; +15,66]` | +0,0410 `[+0,0182; +0,0640]` |
| Prima della soglia | ratings_10 | +19,61 pp `[+9,80; +31,37]` | +0,0924 `[+0,0446; +0,1377]` |
| Dopo la soglia | ratings_6 | +3,01 pp `[+0,60; +6,02]` | +0,0101 `[-0,0091; +0,0290]` |
| Dopo la soglia | ratings_10 | +7,84 pp `[+1,96; +15,69]` | +0,0472 `[+0,0048; +0,0898]` |

## Interpretazione

Hit@50 misura la copertura entro i primi 50 risultati; nDCG@50 premia maggiormente le posizioni più alte. Il benchmark contiene 101 candidati per utente.

Classificatore logistico, probabilità, soglie e bundle operativo non sono stati modificati.
