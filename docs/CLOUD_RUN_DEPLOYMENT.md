# Google Cloud Run Deployment Guide

This repository hosts the Ultimate Tic-Tac-Toe web app on **Google Cloud Run** using the CPU-only PyTorch [Dockerfile](../Dockerfile).

- **Project ID:** `recursive-ttt-webapp-2026` (tracked in [`.firebaserc`](../.firebaserc))
- **Service:** `recursive-ttt` (`us-east1`)
- **Live URLs:**
  - Custom URL: `https://recursive-ttt.cloud.run`
  - Default Cloud Run URL: `https://recursive-ttt-895054021014.us-east1.run.app`

## Prerequisites

1. Make sure Git LFS checkpoints are pulled locally before deploying (otherwise `checkpoints/transformer_best.pt` will only be a 133-byte pointer file):
   ```bash
   git lfs pull
   ```
2. Verify `gcloud` is pointed at the project:
   ```bash
   gcloud config set project recursive-ttt-webapp-2026 --quiet
   ```

## Deploying a New Revision

Cloud Run builds from `Dockerfile` using `.gcloudignore` to upload only the web runtime files and promoted checkpoints (`checkpoints/transformer_best.pt` and rollback `checkpoints/best_ever_model.pt`):

```bash
CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF gcloud run deploy recursive-ttt \
  --project=recursive-ttt-webapp-2026 \
  --source . \
  --region=us-east1 \
  --memory=1Gi \
  --cpu=2 \
  --min-instances=0 \
  --max-instances=2 \
  --session-affinity \
  --allow-unauthenticated \
  --labels=managed-by=antigravity \
  --quiet
```

## Notes on Cost & Architecture

- **Scale-to-zero (`--min-instances=0`)**: Costs $0 when idle and stays within Google Cloud Run's permanent monthly Always Free tier for typical solo vs. AI usage (solo AI games use short REST requests; Socket.IO connects only when entering a PvP room).
- **Cost guardrail (`--max-instances=2`)**: Caps concurrent container instances during traffic spikes.
- **Health check**: `GET /healthz` returns `200 {"status": "ok"}` once the model checkpoint is loaded (`503` while loading).
- **Port binding**: `web_app/app.py` automatically binds `0.0.0.0:$PORT` (default `8080`) when running in Cloud Run (`K_SERVICE` set), while keeping port `5001` for local development.
