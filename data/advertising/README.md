# Catalogo pubblicitario SII

Questa cartella contiene campagne pubblicitarie separate dal catalogo dei
prodotti utilizzato dal recommender.

## Struttura

- `catalog/campaigns.json`: anagrafica delle campagne, associazione opzionale
  con `item_id`, categoria, CTA, priorità e stato;
- `catalog/creatives.json`: varianti grafiche associate alle campagne;
- `embeddings/banner_embeddings.npz`: prototipi semantici normalizzati delle
  sottocategorie;
- `banners/<campaign_id>/`: file PNG effettivamente proiettati nel video.

Il catalogo comprende 36 campagne prodotto, 65 campagne di sottocategoria e
7 campagne generiche di categoria, per un totale di 108 campagne e 180 file
grafici. Le campagne prodotto dispongono delle varianti
`product`, `compact` e `category`.

## Selezione

La pipeline cerca, nell'ordine:

1. una campagna attiva con lo stesso `item_id` del prodotto raccomandato;
2. una campagna della sottocategoria individuata dal router semantico, solo
   quando il routing supera la soglia di confidenza;
3. una campagna attiva della stessa categoria;
4. soltanto se il catalogo non offre risultati, una creatività sintetica
   generata a runtime.

## Rigenerazione

Dal root del progetto:

```powershell
.\.venv\Scripts\python.exe scripts\build_ad_catalog.py --products-per-category 6 --force
```

Il comando ricostruisce il catalogo usando i prodotti reali presenti nel
database locale e mantiene separati i dati di raccomandazione dagli asset
pubblicitari.

Il router usa `sentence-transformers/all-MiniLM-L6-v2`, lo stesso spazio
semantico degli embedding prodotto del recommender. Il routing e' gerarchico:
la categoria Amazon limita le sottocategorie candidate; gli override verso
`health` richiedono termini espliciti e sono vincolati alla sottocategoria
corretta. Nei casi con margine insufficiente viene usata la campagna generica
di categoria, evitando associazioni arbitrarie. La tassonomia e le keyword di
supporto sono definite in `sii_pipeline/ad_taxonomy.py`.
