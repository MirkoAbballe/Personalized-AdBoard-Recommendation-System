# Profili severi e segnale semantico

Nessuna modifica al modello, alla soglia 0,725 o ai voti locali. Nessun nuovo utilizzo del test.

## Coorti con almeno sei voti osservati

| Quota di positivi osservati | Esempi train | Utenti train | Esempi validation | Positivi target | Probabilità media |
|---|---:|---:|---:|---:|---:|
| positive_rate_0_to_20pct | 385 | 52 | 5 | 0 | 38.62% |
| positive_rate_over20_to50pct | 1993 | 287 | 41 | 26 | 63.22% |
| positive_rate_over50pct | 13507 | 2151 | 386 | 327 | 81.22% |

Il gruppo <=20% ha pochi casi: le sue metriche non consentono una conclusione affidabile sulla calibrazione o sulle prestazioni per utenti severi.

## MirkoA: costruzione del profilo semantico

Voti: 386; centro attenuato 2.822280; pesi q>0: 168; q<0: 218.
Massa positiva 40.128756; massa negativa assoluta 104.628497.
Il 100.00% dei candidati ha coseno negativo con il profilo semantico.
Primo candidato: categoria 0.617252, semantica 0.383213, content-based combinato 0.476828; probabilità meta 56.80%.

## Controllo locale leave-one-out: segnali, non probabilità

Ogni voto target viene escluso prima del calcolo del centro e del profilo. La categoria resta identica nelle varianti semantiche. Nessuna predizione collaborativa o meta viene modificata.

| Segnale | AUC locale | Average precision locale | Media sui target positivi | Media sui target negativi |
|---|---:|---:|---:|---:|
| category_only | 0.746898 | 0.255855 | 0.539697 | 0.400997 |
| semantic_signed | 0.747644 | 0.250689 | 0.378620 | 0.326302 |
| semantic_positive_only | 0.742491 | 0.198749 | 0.726336 | 0.684590 |
| content_current | 0.798902 | 0.319790 | 0.443051 | 0.356180 |
| content_positive_only | 0.801614 | 0.242917 | 0.651680 | 0.571153 |

## Esito della diagnosi

Il gruppo di training con almeno sei voti e al massimo il 20% di positivi contiene 385 esempi da 52 utenti (su 15.885 esempi con profilo completo). La validation corrispondente contiene soltanto cinque target, tutti negativi. Non è possibile stimare AUC o recall dei positivi per questa coorte, né concludere che il sistema sottostimi sistematicamente gli utenti severi.

Nel profilo locale la massa assoluta dei pesi semantici negativi è circa 2,61 volte quella positiva. Tutti i candidati hanno coseno negativo, ma ciò non equivale a un segnale privo di capacità discriminante: il content-based attuale ottiene AUC locale 0,7989 e average precision 0,3198. Considerare solo i pesi q positivi porta l'AUC a 0,8016 ma abbassa l'average precision a 0,2429, pur aumentando nettamente i valori del segnale. Questo semplice intervento non offre quindi un miglioramento univoco, e non è stato integrato.

Il prossimo esperimento dovrebbe costruire una verifica multi-utente adeguata per i profili severi, con target positivi e negativi reali nascosti, senza spostare utenti tra split. Solo dopo tale verifica avrebbe senso scegliere una variante semantica e riaddestrare/calibrare il meta-modello: non basta alzare i punteggi per farli superare alla soglia.

## Limiti e prossima verifica

- Molti voti negativi possono spostare il centroide firmato in direzione opposta a caratteristiche semantiche comuni a molti prodotti. Un coseno basso non prova da solo un errore del modello.
- La somma dei pesi negativi non va confusa con la quota di etichette negative: il peso dipende dal centro personale, per cui anche un voto da 3 stelle puo avere q positivo.
- La prova locale serve a isolare un possibile limite del segnale; non dimostra un miglioramento generalizzabile, né che le probabilità attuali siano sottostimate.
- Prima di modificare la semantica occorre un confronto multi-utente su profili severi, con target nascosti e split disgiunti, e riaddestrare/calibrare il meta-modello per le nuove feature.
- Le valutazioni aggiunte per simulazione influenzano il profilo come quelle manuali; non sono state rimosse o alterate.
