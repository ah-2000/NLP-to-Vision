# NLP to Vision Model

Semantic video search over live camera streams. Type natural-language queries
like *"a man in a yellow shirt running"* and retrieve the matching clips.

Built on the plan in [plan.md](plan.md).

## Architecture

```
RTSP / Video / Webcam / HTTP
        |
        v
  [ ingestion ]   Phase 1 — motion filter + YOLOv11-Nano + sampling
        |
        v
  [ embeddings ]  Phase 2 — CLIP image encoder (+ Grounding DINO / SAM 2)
        |
        v
  [ storage ]     Phase 3 — pluggable vector DB (Chroma | Milvus) + clip buffer
        |
        v
  [ search ]      Phase 4 — text encoder + cosine similarity
        |
        v
  [ dashboard ]   Streamlit UI
```

## Layout

| Path | Purpose |
|------|---------|
| [config/](config/) | YAML config + pydantic settings loader |
| [src/ingestion/](src/ingestion/) | Stream readers, motion filter, detector, sampler |
| [src/embeddings/](src/embeddings/) | CLIP encoder, Grounding DINO stub, SAM 2 stub |
| [src/storage/](src/storage/) | Vector store interface + Chroma / Milvus adapters + clip buffer |
| [src/search/](src/search/) | Query encoder + retriever |
| [src/pipeline/](src/pipeline/) | End-to-end indexer worker |
| [src/utils/](src/utils/) | Logging + video helpers |
| [dashboard/](dashboard/) | Streamlit app |
| [scripts/](scripts/) | Entry-point CLIs |
| [data/](data/) | Local clips, sampled frames, model weights (gitignored) |
| [notebooks/](notebooks/) | Experimentation |

## Quickstart

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py
python scripts/run_indexer.py --source samples/test.mp4
python scripts/run_dashboard.py
```

Configure cameras and models in [config/config.yaml](config/config.yaml).
