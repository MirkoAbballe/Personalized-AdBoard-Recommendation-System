# Ingestion DL

Questa cartella contiene esclusivamente gli artefatti prodotti dalla pipeline
di segmentazione YOLO/SAHI/SAM3 e importati nel progetto SII.

```text
dl/
├── incoming/       # export originali provenienti da Colab
└── consolidated/   # timeline validata consumata dall'applicazione
```

## `incoming/`

Ogni esecuzione DL deve essere copiata in una sottocartella distinta, ad
esempio:

```text
incoming/
├── segment_001/
│   ├── detections.jsonl
│   ├── video_info.json
│   ├── annotated_video.mp4
│   └── masks/
└── segment_002/
```

Gli export presenti in `incoming/` sono sorgenti immutabili: il consolidatore
li legge ma non li modifica.

## `consolidated/`

Contiene la timeline DL unica usata dalla proiezione pubblicitaria:

```text
consolidated/
├── video_inferenza_full.mp4
├── detections.jsonl
├── video_info.json
├── id_mapping.json
├── validation_report.json
└── masks/
```

Per rigenerarla:

```powershell
.\.venv\Scripts\python.exe scripts\consolidate_sii_dataset.py `
  --segment data\ingestion\dl\incoming\segment_001 `
  --segment data\ingestion\dl\incoming\segment_002 `
  --video C:\percorso\video_parte_1.mp4 `
  --video C:\percorso\video_parte_2.mp4
```

Il percorso di output predefinito è
`data/ingestion/dl/consolidated/`.
