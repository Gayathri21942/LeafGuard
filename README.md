# LeafGuard

AI-powered plant leaf disease detection — 39-class PlantVillage classifier (EfficientNet-B0) with treatment recommendations. Modernized successor to [manthan89-py/Plant-Disease-Detection](https://github.com/manthan89-py/Plant-Disease-Detection).

## Stack

- **ML**: PyTorch + torchvision (EfficientNet-B0 transfer learning)
- **Backend**: FastAPI + Uvicorn (Python 3.11+)
- **Frontend**: React + Vite + Tailwind + TypeScript

## Project layout

```
leafguard/
├── app/            # FastAPI web layer (routes, services, config)
├── model/          # ML pipeline (model def, transforms, train/eval/predict)
├── data/           # class_names.txt + disease_info.json (+ PlantVillage/ images, gitignored)
├── frontend/       # React SPA
├── checkpoints/    # trained .pt weights (gitignored)
├── tests/          # pytest suite
├── train_colab.ipynb  # one-click GPU training on Google Colab
└── Dockerfile / docker-compose.yml
```

## Quick start (local)

```bash
pip install -r requirements.txt

# 1. Train (or use Colab notebook, then drop leafguard.pt into checkpoints/)
python -m model.train --data-dir data/PlantVillage/Plant_leave_diseases_dataset_without_augmentation --output checkpoints/leafguard.pt

# 2. Run API + frontend (serves built frontend if frontend/dist exists)
uvicorn app.main:app --reload --port 8000
# docs: http://localhost:8000/docs

# Frontend dev server (proxies API to :8000)
cd frontend && npm install && npm run dev   # http://localhost:5173
```

## Training on Colab (recommended — free T4 GPU)

Open `train_colab.ipynb` in [Google Colab](https://colab.research.google.com), set runtime to GPU, run all cells, download `leafguard.pt` into `checkpoints/`.

## API

| Endpoint | Method | Description |
|---|---|---|
| `/predict` | POST | Multipart image upload → top-3 predictions + treatment info |
| `/health` | GET | Service/model status |
| `/classes` | GET | All 39 class labels |

Response includes `top_predictions[]` (confidence + disease info), `healthy_confidence`, `low_confidence` flag, and a `warning` when the image isn't a clear leaf (`Background_without_leaves` class + confidence thresholds).

## Docker

```bash
docker compose up --build   # backend :8000, frontend dev :5173
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```
