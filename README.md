# Mnemosyne

Mnemosyne is a synthetic EEG to image demo that streams simulated brain states from a FastAPI backend to a React frontend and turns those states into live generative visuals.

## What is included

- `backend/` real-time API and WebSocket pipeline
- `frontend/` dashboard for live neural state visualization
- `notebooks/` project notebooks that show the experiment progression
- `output/` selected sample artifacts from the synthetic pipeline
- `docs/Patent_Receipt.png` supporting documentation asset

## What is intentionally excluded

- Real EEG datasets
- Local model caches
- Trained artifacts not required for the shared project history
- `node_modules`

## Project flow

1. Synthetic EEG epochs are generated for calm, focused, and aroused states.
2. Band-power features are extracted and classified.
3. Class probabilities update an 8D latent representation.
4. The latent state drives prompt generation for image synthesis.
5. The frontend receives live updates over WebSocket.

## Running locally

### Backend

Install the Python dependencies you use for the project, then run:

```bash
python backend/main.py
```

The backend uses `models/hf_cache/` as a local cache directory by default. If the diffusion models are not already cached, `diffusers` may download them on first use.

### Frontend

```bash
cd frontend
npm install
npm start
```

The frontend expects the backend at `http://localhost:8000`.
