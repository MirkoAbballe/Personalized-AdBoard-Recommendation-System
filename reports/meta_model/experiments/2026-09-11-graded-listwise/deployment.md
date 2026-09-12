# Integrazione operativa del LambdaRank graduato

Il candidato `graded_leaves15` è stato integrato su richiesta esplicita
dell'utente l'11 settembre 2026.

- artefatto: `models/recommender/graded_lambdarank_leaves15.txt`;
- SHA-256: `3fa94ff9f14f9e24657e1f0b79805081f5feefc9eb0b87b5514e9c3911ade785`;
- feature: 28 segnali runtime, probabilità logistica e fallback adattivo;
- attivazione: almeno 6 valutazioni osservate;
- peso di fusione: 0,60;
- ammissione: invariata, basata su `recommendation_score` e soglia 0,725;
- ordinamento: basato sul distinto `ranking_score`;
- backup: `models/recommender/backup-before-graded-ranker-20260911/meta_model.json`.

La regressione logistica, la calibrazione, le basi collaborative e le soglie
non sono state modificate. Il reranker non può ammettere un prodotto sotto
soglia; in presenza di selezione protetta, i prodotti già sopra soglia
mantengono priorità assoluta.

Verifiche effettuate:

- 136 test automatici superati;
- 37 profili congelati con parità delle feature e massimo errore di
  probabilità `2,22e-16`;
- artefatto LightGBM di 30 feature validato tramite hash;
- account `mirkoA`: 60 candidati sopra 0,725, primo candidato con probabilità
  0,7499 e reranker `graded_lambdarank` attivo;
- applicazione riavviata e risposta HTTP 200 su `http://127.0.0.1:7860`.

Il confronto quantitativo resta esplorativo perché il test storico è stato
consultato anche negli esperimenti precedenti.
