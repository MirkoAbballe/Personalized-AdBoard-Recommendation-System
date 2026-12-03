# 🎯 Personalized AdBoard Recommendation System

### Sistema ibrido di raccomandazione e Dynamic Virtual Advertising per video calcistici

Abballe Mirko · Sistemi Intelligenti per Internet · Università Roma Tre · A.A. 2025/2026

---

## 📌 Panoramica

Questo progetto completa la pipeline di Computer Vision sviluppata in
[AdBoard Instance Segmentation](https://github.com/MirkoAbballe/AdBoard-Instance-Segmentation).
Il progetto precedente individua e segmenta i pannelli pubblicitari presenti
nei video calcistici; questo repository stabilisce **quale contenuto mostrare
a ciascun utente** e lo proietta sulle superfici rilevate.

Il sistema integra:

- un catalogo e-commerce reale derivato da Amazon Reviews 2023;
- profilazione esplicita tramite valutazioni da 1 a 5 stelle;
- content-based filtering semantico e per categoria;
- item-based e user-based collaborative filtering;
- una regressione logistica calibrata per stimare la probabilità di gradimento;
- un reranker LambdaRank per ottimizzare l’ordine della Top-N;
- generazione di creatività pubblicitarie personalizzate;
- compositing prospettico e temporalmente stabile sui pannelli segmentati;
- una GUI locale Gradio con onboarding, catalogo, raccomandazioni e spiegazioni XAI.

Il risultato è un prototipo end-to-end di **pubblicità virtuale personalizzata**:
la Computer Vision determina *dove* inserire il contenuto, mentre il recommender
decide *cosa* mostrare.

---

## 🔗 Continuità con il progetto di Deep Learning

La segmentazione non viene rieseguita durante l’uso dell’applicazione. Il
sistema importa gli output prodotti dalla pipeline YOLOv11n-seg, SAHI e SAM3:

- video sorgente;
- maschere binarie dei pannelli;
- quadrilateri delle superfici;
- `track_id` delle componenti visibili;
- `surface_track_id` delle superfici persistenti;
- metadati temporali raccolti in `detections.jsonl` e `video_info.json`.

<p align="center">
  <img src="assets/mosaic_readme.png" alt="Pipeline di segmentazione dei pannelli: frame originale, rilevamento YOLO, rifinitura SAM3 e maschera finale" width="100%">
</p>

<p align="center">
  <em>Dal frame originale alla maschera finale del pannello pubblicitario.</em>
</p>

Questi artefatti costituiscono il collegamento fra i due progetti:

```text
AdBoard Instance Segmentation
        │
        │  video + masks + quad + tracking
        ▼
Personalized AdBoard Recommendation System
        │
        │  profilo utente + ranking + creatività
        ▼
Video con pubblicità virtuale personalizzata
```

---

## 🏗️ Architettura end-to-end

```text
┌──────────────────────────────────────────────────────────────────────┐
│  1. PROFILO UTENTE                                                  │
│  • onboarding e valutazioni 1–5 stelle                              │
│  • preferenze categoriali e profilo semantico                       │
│  • stile valutativo e confidence                                    │
└───────────────────────────────┬──────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│  2. SEGNALI DI RACCOMANDAZIONE                                      │
│  • content-based                                                    │
│  • item-based collaborative filtering                               │
│  • user-based collaborative filtering                               │
│  • popolarità Amazon                                                │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ 16 feature
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│  3. META-MODELLO LOGISTICO                                          │
│  P(rating ≥ 4 | utente, prodotto)                                   │
│  • ammissione: 0,60 in cold-start/warm-up; 0,725 dal sesto voto     │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ candidati ammessi
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│  4. RERANKER LAMBDARANK                                             │
│  • 30 ingressi                                                      │
│  • rilevanza graduata dalle stelle                                  │
│  • riordina la Top-N senza modificare probabilità o soglia          │
└───────────────────────────────┬──────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│  5. DYNAMIC VIRTUAL ADVERTISING                                     │
│  • selezione di massimo quattro prodotti                            │
│  • generazione dei banner                                           │
│  • proiezione sulle superfici SAM3, agganciata al pannello fisico   │
│  • stabilizzazione temporale, occlusioni e codifica H.264           │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 🧠 Sistema di raccomandazione

### Segnali di primo livello

| Componente | Informazione utilizzata | Output |
|---|---|---|
| Content-based | Categoria, titolo, marca/store, descrizione ed embedding del prodotto | Affinità utente-prodotto in `[0,1]` |
| Item-based CF | Pattern di voto degli utenti Amazon sugli item comuni | Predizione in stelle e confidence |
| User-based CF | Utenti storici simili che hanno valutato il candidato | Predizione in stelle e confidence |
| Popolarità | Media e numerosità dei rating nello split di supporto | Prior in `[0,1]` |
| Stile valutativo | Media, dispersione e quota di voti positivi dell’utente | Feature contestuali del profilo |

Le similarità collaborative sono centrate sulle medie personali e
regolarizzate in base al numero di osservazioni comuni. Similarità negative e
voti bassi rimangono informativi: possono ridurre o invertire il contributo di
un vicino.

### Meta-modello probabilistico

Il primo stadio supervisionato è una regressione logistica standardizzata e
calibrata con 16 feature:

```math
\widehat p(u,i)=\sigma\!\left(\beta_0+\sum_{j=1}^{16}\beta_jz_j(u,i)\right),
\qquad
\sigma(t)=\frac{1}{1+e^{-t}}.
```

L’etichetta vale `1` quando il rating nascosto è almeno pari a 4 stelle e `0`
altrimenti. La quantità `p̂(u,i)` è quindi la probabilità stimata che l’utente
apprezzi il prodotto, non il voto previsto.

Il modello attivo usa `StandardScaler` e `LogisticRegression` con
regolarizzazione L2. È stato addestrato su **114.059 esempi leave-one-out reali**
costruiti dal campione storico ampliato a 60.000 utenti.

### Cold-start e warm-up

Il comportamento dipende dal numero di valutazioni osservate `nᵤ`:

```text
nᵤ = 0       → popolarità Amazon
1 ≤ nᵤ ≤ 5   → miscela progressiva fra probabilità meta e popolarità
nᵤ ≥ 6       → probabilità meta completa + reranking LambdaRank
```

Durante il warm-up viene applicato `αᵤ = min(1, nᵤ/6)`. La soglia operativa è
`0,60` nei profili cold/warm e `0,725` dal sesto voto. Abbassare o alzare la
soglia modifica l’ammissione dei candidati, non le probabilità prodotte dal
modello.

### Reranking LambdaRank

LambdaRank è un modello di Learning to Rank, non un regressore di rating. Per
ogni coppia utente-prodotto produce uno score reale `L(u,i)` utile soltanto per
il confronto fra i candidati dello stesso utente.

Il modello utilizza 30 ingressi:

- le 16 feature del meta-modello;
- 12 indicatori aggiuntivi di storico e affidabilità collaborativa;
- la probabilità corrente del meta-modello;
- lo score della baseline adattiva.

Le etichette di rilevanza usate durante il training sono:

| Rating reale | Rilevanza LambdaRank |
|---:|---:|
| 1–2 stelle | 0 |
| 3 stelle | 1 |
| 4 stelle | 2 |
| 5 stelle | 3 |

I prodotti non osservati ricevono rilevanza zero con peso ridotto, poiché non
sono negativi certi. Il punteggio di ordinamento combina i ranghi relativi del
primo e del secondo stadio:

```math
S_{rank}(u,i)=0{,}40\,\rho(\widehat p(u,i))
              +0{,}60\,\rho(L(u,i)).
```

LambdaRank è attivo soltanto da sei valutazioni. Non può promuovere un prodotto
sotto soglia a raccomandazione forte: modifica esclusivamente l’ordine dei
candidati già ammessi.

---

## 🎥 Pubblicità virtuale personalizzata

Per ogni utente il sistema seleziona fino a quattro prodotti ammessi dal
recommender, favorendo anche la diversità delle categorie. Per ogni prodotto
viene scelta o generata una creatività con titolo, categoria, immagine e
prezzo.

Durante il rendering:

1. i frammenti con lo stesso `surface_track_id` vengono trattati come un’unica superficie;
2. la stessa creatività rimane assegnata alla superficie nel tempo;
3. la variante della creatività (`product`, `compact` o `category`) viene scelta in base alle proporzioni del pannello;
4. il moto della camera viene stimato frame per frame con optical flow Lucas–Kanade e RANSAC sullo sfondo, escludendo pannelli e grafica TV;
5. la posizione della creatività lungo il pannello segue il moto della camera: non viene ricentrata sulla porzione visibile individuata da SAM3, che ai bordi del frame è tagliata;
6. la scala verticale viene allineata ai bordi superiore e inferiore reali del nastro, filtrati nel tempo per eliminare l’ondeggiamento;
7. lungo i nastri LED la creatività viene ripetuta, come sui pannelli reali, così resta coerente quando la camera scopre nuove parti del cartellone;
8. la maschera SAM3 conserva le occlusioni di giocatori, porte e altri oggetti;
9. FFmpeg genera un MP4 H.264/YUV420p mantenendo l’audio originale.

Nella forma più semplice il compositing corrisponde a un’omografia seguita da
una fusione con la maschera:

```text
H = getPerspectiveTransform(creative_quad, surface_quad)
W = warpPerspective(creative, H)
frame_out = (1 - alpha × mask) × frame + alpha × mask × W
```

Sui nastri con bordi stimati, la fase orizzontale della texture viene invece
trasportata dal moto della camera e la coordinata verticale segue i bordi del
nastro; una leggera modulazione di luminosità integra la creatività con
l’illuminazione della scena.

### Esempio: output DL e output SII sullo stesso frame

Frame 848 dell’export `Inferenza2` (Liverpool–Manchester United). La pipeline
DL fornisce soltanto la geometria: maschere, quadrilateri e identità delle
superfici, indipendenti dall’utente.

<p align="center">
  <img src="assets/esempio_dl_maschere.jpg" alt="Output DL: maschere e quadrilateri delle superfici 1 e 3" width="100%">
</p>

<p align="center">
  <em>Output DL: due superfici (<code>surface_track_id</code> 1 e 3), ciascuna composta da tre componenti.</em>
</p>

La pipeline SII usa la stessa geometria per proiettare le creatività dei
prodotti raccomandati a uno specifico utente:

<p align="center">
  <img src="assets/esempio_sii_frame.jpg" alt="Output SII: frame del video personalizzato" width="100%">
</p>

<p align="center">
  <img src="assets/esempio_zoom_prima_dopo.jpg" alt="Ingrandimento della superficie 3 prima e dopo il rendering" width="80%">
</p>

<p align="center">
  <em>Output SII: frame personalizzato e ingrandimento della superficie 3, prima (sopra) e dopo (sotto) il rendering.</em>
</p>

> Il video sorgente di questo export contiene già le annotazioni diagnostiche
> della preview DL (riquadri arancioni), che restano quindi visibili anche nel
> risultato. Con un video sorgente pulito, allineato agli stessi frame, il
> rendering non le contiene.

La GUI permette di generare un’anteprima di 15 secondi oppure il video
completo. Gli output vengono memorizzati in
`data/runtime/personalized_videos/` e riutilizzati finché profilo, ranking,
input DL e versione del renderer non cambiano.

---

## 🖥️ Applicazione e Explainable AI

La GUI locale permette di:

- creare un profilo senza autenticazione remota;
- completare un onboarding guidato;
- navigare e valutare il catalogo;
- consultare la Top-10 animata e la Top-50;
- filtrare i prodotti in base al contributo user-based;
- modificare le valutazioni e analizzare lo storico personale;
- generare video pubblicitari personalizzati;
- aprire la spiegazione locale di ogni raccomandazione.

La spiegazione XAI mostra:

- profilo categoriale e semantico utilizzato;
- predizioni item-based e user-based con i rispettivi vicini;
- confidence, pesi effettivi e contributi dei segnali;
- valori delle 16 feature e contributi additivi al logit;
- intercetta, logit e probabilità del meta-modello;
- score grezzo LambdaRank, score finale di ranking e posizione del candidato.

Lo score LambdaRank viene presentato separatamente perché non rappresenta una
probabilità né un voto.

---

## 📊 Risultati

### Classificazione del meta-modello

La probabilità è stata valutata su un test congelato di 3.626 esempi reali.
Sull’intero test:

| Metrica | Valore |
|---|---:|
| ROC-AUC | **0,6959** |
| Log-loss | **0,4285** |

Le metriche decisionali seguenti riguardano i 533 profili completi, ai quali si
applica la soglia operativa `0,725`:

| Metrica | Valore |
|---|---:|
| Accuracy | 76,74% |
| Balanced accuracy | 64,44% |
| Precisione | 88,01% |
| Recall | 83,22% |
| Specificità | 45,65% |
| F1 | 85,55% |

### Ranking dopo la soglia di ammissione

Il benchmark confronta per ogni utente un prodotto positivo nascosto con 100
prodotti non osservati. I distrattori non devono essere interpretati come
negativi certi.

| Profilo | Configurazione | Hit@10 | nDCG@10 | Hit@50 | nDCG@50 |
|---|---|---:|---:|---:|---:|
| 6 voti | Solo probabilità meta | 57,83% | 0,3776 | 74,10% | 0,4163 |
| 6 voti | Meta + LambdaRank | **62,65%** | **0,3923** | **77,11%** | **0,4264** |
| 10 voti | Solo probabilità meta | 45,10% | 0,2707 | 62,75% | 0,3133 |
| 10 voti | Meta + LambdaRank | **49,02%** | **0,3080** | **70,59%** | **0,3605** |

La regressione logistica e LambdaRank hanno quindi ruoli differenti: la prima
ottimizza classificazione, calibrazione e interpretabilità; il secondo migliora
la posizione relativa dei prodotti nella Top-N.

> **Nota metodologica:** il test è stato consultato durante più iterazioni
> esplorative. I risultati descrivono il prototipo interno e non costituiscono
> una stima finale su un test esterno mai osservato.

---

## 🗂️ Dataset

### Amazon Reviews 2023

Il recommender usa un catalogo fisso di **20.000 prodotti reali**, distribuiti
in modo bilanciato fra sei macro-categorie:

- automotive;
- beauty;
- entertainment;
- food;
- sport;
- technology.

I dati vengono separati per utente. Lo split di supporto alimenta similarità
collaborative e popolarità, mentre training, validation e test sono usati per
il meta-modello. Gli esempi supervisionati vengono costruiti nascondendo il
rating del candidato prima di calcolare profilo e segnali, evitando che il voto
target entri nelle feature.

### Output della segmentazione

Ogni video selezionabile nella GUI deve trovarsi sotto:

```text
data/ingestion/dl/datasets/<nome_dataset>/
├── video_info.json
├── detections.jsonl
├── masks/
└── <video_sorgente>.mp4
```

Il nome del video deve coincidere con il campo `source_video` di
`video_info.json`, altrimenti il dataset non compare nella GUI. Il video deve
essere lo stesso usato per la segmentazione (stessi frame, risoluzione e fps),
preferibilmente nella versione pulita e non nella preview annotata.

I video, le maschere e i dataset grezzi sono voluminosi e non devono essere
duplicati nel repository Git. Le istruzioni per importarli sono disponibili in
[`docs/DL_DATASET.md`](docs/DL_DATASET.md).

---

## 📁 Struttura del repository

```text
ProgettoSII/
├── app/
│   └── main.py                         # GUI Gradio
├── assets/
│   ├── creatives/                     # creatività di fallback
│   ├── esempio_*.jpg                  # esempio output DL / output SII
│   └── mosaic_readme.png              # output della segmentazione DL
├── data/
│   ├── advertising/                   # catalogo e banner pubblicitari
│   ├── external/                      # sorgenti Amazon locali
│   ├── ingestion/dl/datasets/         # output YOLO/SAHI/SAM3
│   ├── processed/amazon_recommender/  # catalogo ed embedding elaborati
│   └── runtime/                       # database e video generati
├── docs/                              # documentazione tecnica e relazione
├── models/recommender/                # logistica, LambdaRank e base CF
├── notebooks/adboard_instance_segmentation/
│                                        # notebook del progetto DL precedente
├── reports/meta_model/                # metriche e risultati sperimentali
├── scripts/                           # build, training, audit e valutazione
├── sii_pipeline/                      # moduli applicativi riutilizzabili
├── tests/                             # test automatici
├── requirements.txt
├── requirements-training.txt
└── README.md
```

---

## 🚀 Quick start

### Requisiti

- Python 3.12 consigliato;
- FFmpeg disponibile nel `PATH` per il rendering video;
- Windows PowerShell per i comandi riportati di seguito.

Verifica FFmpeg con:

```powershell
ffmpeg -version
```

### Installazione

```powershell
git clone https://github.com/MirkoAbballe/Personalized-AdBoard-Recommendation-System.git
Set-Location Personalized-AdBoard-Recommendation-System

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Per gli script di training e valutazione:

```powershell
python -m pip install -r requirements-training.txt
```

### Avvio

```powershell
python -m app.main
```

La GUI viene aperta su:

```text
http://127.0.0.1:7860
```

Per usare una porta diversa o impedire l’apertura automatica del browser:

```powershell
python -m app.main --port 7861 --no-browser
```

Il database locale viene creato automaticamente in
`data/runtime/sii_recommender.db`. Il prototipo usa soltanto un nome utente e
non implementa password: è destinato all’esecuzione locale, non a un ambiente
di produzione esposto in rete.

---

## 🔬 Riproducibilità

### Recommender Amazon ed embedding

```powershell
python -m scripts.download_amazon_reviews_2023
python -m scripts.build_amazon_recommender
python -m scripts.build_semantic_embeddings
```

### Meta-modello logistico

Per evitare di sovrascrivere il bundle attivo, usare una nuova cartella di
output:

```powershell
python -m scripts.audit_amazon_catalog_ratings `
  --output reports/meta_model/data_audit/run-new

python -m scripts.train_expanded_meta_model `
  --output reports/meta_model/experiments/run-expanded60k
```

### LambdaRank graduato

```powershell
python -m scripts.train_graded_listwise_ranker `
  --output reports/meta_model/experiments/run-graded-lambdarank
```

### Valutazione Top-10 e Top-50

```powershell
python -m scripts.evaluate_top50_ranker `
  --output reports/meta_model/experiments/run-top50
```

Gli script sperimentali salvano i risultati separatamente e non sostituiscono
automaticamente il modello caricato dall’applicazione.

---

## ✅ Test

La suite corrente contiene **107 test automatici** dedicati a recommender,
persistenza, modello integrato, LambdaRank, advertising, stabilizzazione del
rendering, tracking e interfaccia:

```powershell
python -m unittest discover -s tests -v
```

---

## 📖 Riferimenti principali

- [AdBoard Instance Segmentation](https://github.com/MirkoAbballe/AdBoard-Instance-Segmentation)
- [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)
- [LightGBM](https://lightgbm.readthedocs.io/)
- [Gradio](https://www.gradio.app/)
- [OpenCV](https://opencv.org/)
- [SAHI](https://github.com/obss/sahi)

---

Abballe Mirko · Sistemi Intelligenti per Internet · Università Roma Tre · 2025/2026
