# Rating Amazon recuperabili per il catalogo attuale

Scansionate 36,405,557 righe nei sei file originali.
Il catalogo resta fisso a 20,000 prodotti. Nessun modello è stato riaddestrato o sostituito.

Disponibili 1,987,633 coppie utente-prodotto uniche, di 1,137,658 utenti.
Negativi reali (rating < 4): 369,465.

## Scenari a confronto

| Campione | Utenti | Rating | Negativi | Media storico | Prodotti con >=3 utenti support | Costo coppie support relativo |
|---|---:|---:|---:|---:|---:|---:|
| Attuale | 30,000 | 223,407 | 40,038 | 7.45 | 6,828 | 1.00x |
| same_users_full_history | 30,000 | 256,145 | 45,357 | 8.54 | 7,619 | 1.61x |
| 60000_users_cap20 | 60,000 | 396,022 | 70,173 | 6.60 | 10,491 | 1.54x |
| 60000_users_cap50 | 60,000 | 405,086 | 71,626 | 6.75 | 10,613 | 1.83x |
| 100000_users_cap50 | 100,000 | 554,667 | 98,791 | 5.55 | 12,707 | 2.06x |

## Split di ciascuno scenario

| Scenario | Split | Utenti | Rating | Positivi | Negativi |
|---|---|---:|---:|---:|---:|
| same_users_full_history | support | 12,074 | 103,397 | 85,227 | 18,170 |
| same_users_full_history | test | 3,626 | 30,697 | 25,322 | 5,375 |
| same_users_full_history | train | 10,507 | 89,691 | 73,735 | 15,956 |
| same_users_full_history | validation | 3,793 | 32,360 | 26,504 | 5,856 |
| 60000_users_cap20 | support | 24,074 | 159,377 | 131,093 | 28,284 |
| 60000_users_cap20 | test | 7,226 | 47,646 | 39,202 | 8,444 |
| 60000_users_cap20 | train | 21,007 | 138,556 | 114,118 | 24,438 |
| 60000_users_cap20 | validation | 7,693 | 50,443 | 41,436 | 9,007 |
| 60000_users_cap50 | support | 24,074 | 163,173 | 134,340 | 28,833 |
| 60000_users_cap50 | test | 7,226 | 48,729 | 40,134 | 8,595 |
| 60000_users_cap50 | train | 21,007 | 141,559 | 116,562 | 24,997 |
| 60000_users_cap50 | validation | 7,693 | 51,625 | 42,424 | 9,201 |
| 100000_users_cap50 | support | 40,074 | 223,218 | 183,622 | 39,596 |
| 100000_users_cap50 | test | 12,026 | 66,766 | 54,776 | 11,990 |
| 100000_users_cap50 | train | 35,007 | 193,576 | 159,125 | 34,451 |
| 100000_users_cap50 | validation | 12,893 | 71,107 | 58,353 | 12,754 |

## Scelta per il prossimo esperimento

Il primo campione da validare è quello da 60.000 utenti con cap 20: amplia il numero di profili conservando i 30.000 utenti originali e i loro split.
Nel risultato di questo audit il cap 50, a parità di 60.000 utenti, aggiunge circa il 2,3% di rating rispetto al cap 20 ma richiede circa il 19% di operazioni di coppia in più sul support.
Il numero assoluto di negativi aumenta, ma la loro percentuale resta circa il 18%: l'espansione non risolve automaticamente lo sbilanciamento.
Questi sono rating storici complessivi, non esempi già pronti per il meta-modello. Lo split train deve essere trasformato in esempi con target nascosti senza usare rating validation/test nei modelli di base.
Per confrontare il prossimo modello con l'attuale, congelare anche gli utenti, i target e i profili del benchmark di riferimento; riportare separatamente gli eventuali nuovi utenti test.
L'audit non esporta un nuovo campione attivo né riaddestra modelli.

## Limiti

- Il 5-core originale può diventare molto sparso dopo il filtro sui soli 20.000 prodotti. Il conteggio utenti include anche storici di un solo item.
- Gli utenti nuovi vengono selezionati per attività, senza leggere il segno del rating; i precedenti utenti e split sono conservati.
- I cap mantengono le coppie già presenti nel campione attuale, aggiungendo poi le interazioni più recenti. Un rating duplicato può essere aggiornato alla versione temporalmente più recente; il conteggio è nel JSON.
- Il supporto di almeno tre utenti per prodotto non garantisce similarità CF: servono sovrapposizioni sulle stesse coppie di prodotti e voti informativi.
- Il costo coppie è la somma n*(n-1)/2 sugli utenti support: misura operazioni potenziali dell'algoritmo attuale, non RAM, durata o numero di archi finali.
- Più rating disponibili non implica automaticamente metriche migliori. Gli scenari sono simulazioni, non nuovi modelli validati.
- Per un nuovo training, costruire CF e popolarità solo sul support. I rating validation/test non devono entrarvi; i target vanno esclusi dai profili.
- La cache SQLite conserva solo ID utente pseudonimizzati, item, rating e timestamp. Non modifica il database degli utenti locali.
