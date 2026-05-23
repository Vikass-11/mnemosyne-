# C:\mnemosyne\backend\main.py
# Mnemosyne Backend Server
# FastAPI + WebSocket — Brain state to browser in real time

import asyncio
import base64
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np

# Resolve repo-relative paths so the project can run outside one machine.
REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_CACHE_DIR = Path(
    os.getenv("MNEMOSYNE_MODEL_CACHE", REPO_ROOT / "models" / "hf_cache")
)
sys.path.append(str(REPO_ROOT))

os.environ["HF_HOME"] = str(MODEL_CACHE_DIR)

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn

# ── Initialize FastAPI app ─────────────────────────────────
app = FastAPI(title="Mnemosyne API", version="1.0.0")

# Allow browser to connect from any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global pipeline state ──────────────────────────────────
pipeline_state = {
    "running": False,
    "current_state": "CALM",
    "confidence": 0.0,
    "probabilities": [1.0, 0.0, 0.0],
    "latent_vector": [0.1, 0.9, 0.2, 0.65, 0.1, 0.25, 0.8, 0.05],
    "prompt": "",
    "epoch_count": 0,
    "current_image_b64": "",
    "generation_time": 0.0,
    "total_latency": 0.0
}

STATE_NAMES = ['CALM', 'FOCUSED', 'AROUSED']
connected_clients = []

# ── Lazy load ML components ────────────────────────────────
# Load on first request to keep startup fast
components = {}

def load_components():
    """Load all ML components once"""
    if components:
        return

    print("Loading ML components...")
    import torch
    from diffusers import DiffusionPipeline, LCMScheduler
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from scipy.signal import welch

    # ── Train classifier on synthetic data ────────────────
    # Same data format as what the server generates
    # Train and inference data match = real predictions
    print("Training classifier on synthetic EEG...")

    np.random.seed(42)
    N_EPOCHS_PER_CLASS = 150
    SFREQ = 160
    N_CHANNELS = 64
    DURATION = 2
    N_SAMPLES = int(SFREQ * DURATION)

    def generate_training_epoch(state):
        t = np.linspace(0, DURATION, N_SAMPLES)
        epoch = np.zeros((N_CHANNELS, N_SAMPLES))
        for ch in range(N_CHANNELS):
            signal = np.zeros(N_SAMPLES)
            if state == 0:  # CALM
                signal += 2.0 * np.sin(
                    2*np.pi*10*t + np.random.uniform(0, 2*np.pi))
                signal += 0.8 * np.sin(
                    2*np.pi*20*t + np.random.uniform(0, 2*np.pi))
                signal += 1.5 * np.random.randn(N_SAMPLES)
            elif state == 1:  # FOCUSED
                signal += 0.5 * np.sin(
                    2*np.pi*10*t + np.random.uniform(0, 2*np.pi))
                signal += 2.5 * np.sin(
                    2*np.pi*20*t + np.random.uniform(0, 2*np.pi))
                signal += 1.5 * np.random.randn(N_SAMPLES)
            elif state == 2:  # AROUSED
                signal += 0.3 * np.sin(
                    2*np.pi*10*t + np.random.uniform(0, 2*np.pi))
                signal += 2.5 * np.sin(
                    2*np.pi*35*t + np.random.uniform(0, 2*np.pi))
                signal += 1.5 * np.random.randn(N_SAMPLES)
            signal *= (1 + 0.2 * np.random.randn())
            epoch[ch] = signal
        return epoch

    def extract_features_train(epoch_data):
        bands = {'delta':(1,4),'theta':(4,8),'alpha':(8,13),
                 'beta':(13,30),'gamma':(30,40)}
        features = []
        for band_name, (low, high) in bands.items():
            for ch in range(epoch_data.shape[0]):
                freqs, psd = welch(
                    epoch_data[ch], fs=SFREQ,
                    nperseg=min(256, epoch_data.shape[1])
                )
                band_mask = (freqs >= low) & (freqs <= high)
                power = psd[band_mask].mean() \
                    if band_mask.sum() > 0 else 0.0
                features.append(power)
        return np.array(features)

    # Generate training data
    X_train = []
    y_train = []
    for state in range(3):
        for _ in range(N_EPOCHS_PER_CLASS):
            epoch = generate_training_epoch(state)
            features = extract_features_train(epoch)
            X_train.append(features)
            y_train.append(state)

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    # Normalize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    # Train SVM
    clf = SVC(
        kernel='rbf',
        C=10,
        gamma='scale',
        probability=True,
        random_state=42
    )
    clf.fit(X_scaled, y_train)

    # Quick accuracy check
    y_pred = clf.predict(X_scaled)
    accuracy = (y_pred == y_train).mean() * 100
    print(f"✓ Classifier trained — training accuracy: {accuracy:.1f}%")

    components['classifier'] = clf
    components['scaler'] = scaler

    # ── Load image generator ───────────────────────────────
    print("Loading image generator...")
    pipe = DiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
        cache_dir=str(MODEL_CACHE_DIR),
        safety_checker=None
    )
    pipe.scheduler = LCMScheduler.from_config(
        pipe.scheduler.config
    )
    pipe.load_lora_weights(
        "latent-consistency/lcm-lora-sdv1-5",
        cache_dir=str(MODEL_CACHE_DIR)
    )
    pipe = pipe.to("cuda")
    components['pipe'] = pipe
    print("✓ Image generator loaded")

    # Latent vectors
    components['base_latent'] = np.array([
        [0.10, 0.90, 0.20, 0.65, 0.10, 0.25, 0.80, 0.05],
        [0.65, 0.40, 0.75, 0.50, 0.60, 0.35, 0.40, 0.30],
        [0.90, 0.10, 0.85, 0.40, 0.90, 0.55, 0.25, 0.85],
    ])
    components['current_latent'] = \
        components['base_latent'][0].copy()
    print("✓ Latent vectors ready")
    print("All components loaded — pipeline ready")

# ── EEG functions ──────────────────────────────────────────
def generate_eeg_epoch(state, n_channels=64, sfreq=160, duration=2):
    """Generate synthetic EEG epoch for given state"""
    n_samples = int(sfreq * duration)
    t = np.linspace(0, duration, n_samples)
    epoch = np.zeros((n_channels, n_samples))

    for ch in range(n_channels):
        signal = np.zeros(n_samples)
        if state == 0:  # CALM
            signal += 2.0 * np.sin(
                2*np.pi*10*t + np.random.uniform(0, 2*np.pi))
            signal += 0.8 * np.sin(
                2*np.pi*20*t + np.random.uniform(0, 2*np.pi))
            signal += 1.5 * np.random.randn(n_samples)
        elif state == 1:  # FOCUSED
            signal += 0.5 * np.sin(
                2*np.pi*10*t + np.random.uniform(0, 2*np.pi))
            signal += 2.5 * np.sin(
                2*np.pi*20*t + np.random.uniform(0, 2*np.pi))
            signal += 1.5 * np.random.randn(n_samples)
        elif state == 2:  # AROUSED
            signal += 0.3 * np.sin(
                2*np.pi*10*t + np.random.uniform(0, 2*np.pi))
            signal += 2.5 * np.sin(
                2*np.pi*35*t + np.random.uniform(0, 2*np.pi))
            signal += 1.5 * np.random.randn(n_samples)
        signal *= (1 + 0.2 * np.random.randn())
        epoch[ch] = signal
    return epoch

def extract_features(epoch_data, sfreq=160):
    """Extract band power features"""
    from scipy.signal import welch
    n_channels = epoch_data.shape[0]
    bands = {'delta':(1,4),'theta':(4,8),'alpha':(8,13),
             'beta':(13,30),'gamma':(30,40)}
    features = []
    for band_name, (low, high) in bands.items():
        for ch in range(n_channels):
            freqs, psd = welch(
                epoch_data[ch], fs=sfreq,
                nperseg=min(256, epoch_data.shape[1])
            )
            band_mask = (freqs >= low) & (freqs <= high)
            power = psd[band_mask].mean() \
                if band_mask.sum() > 0 else 0.0
            features.append(power)
    return np.array(features)

def update_latent(probabilities, smoothing=0.7):
    """Update latent vector with smoothing"""
    base = components['base_latent']
    current = components['current_latent']
    target = np.zeros(8)
    for i, prob in enumerate(probabilities):
        target += prob * base[i]
    components['current_latent'] = (
        smoothing * current + (1 - smoothing) * target
    )
    return components['current_latent']

def latent_to_prompt(v):
    """Convert latent vector to SD prompt"""
    parts = []
    parts.append("explosive" if v[0] > 0.6 else
                 "gentle" if v[0] > 0.3 else "still")
    parts.append("chaotic" if v[1] < 0.3 else
                 "balanced" if v[1] < 0.6 else "serene")
    parts.append("intricate" if v[2] > 0.6 else
                 "detailed" if v[2] > 0.3 else "minimal")
    parts.append("warm golden tones" if v[3] > 0.6 else
                 "cool blue tones" if v[3] < 0.3 else "neutral tones")
    parts.append("fast motion blur" if v[4] > 0.6 else
                 "perfectly still" if v[4] < 0.3 else "gentle movement")
    parts.append("dark moody" if v[5] > 0.6 else
                 "bright luminous" if v[5] < 0.3 else "soft light")
    parts.append("organic nature forest" if v[6] > 0.6 else
                 "geometric artificial" if v[6] < 0.3 else "mixed")
    parts.append("wild fractal chaos" if v[7] > 0.6 else
                 "ordered symmetric" if v[7] < 0.3 else "dynamic energy")
    style = "dramatic cinematic 8k" if v[0] > 0.6 \
        else "photorealistic soft 8k"
    return ", ".join(parts) + f", {style}, digital art"

def image_to_base64(image):
    """Convert PIL image to base64 string for browser"""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    img_bytes = buffer.getvalue()
    return base64.b64encode(img_bytes).decode('utf-8')

# ── WebSocket broadcast ────────────────────────────────────
async def broadcast(data: dict):
    """Send data to all connected browser clients"""
    if not connected_clients:
        return
    message = json.dumps(data)
    disconnected = []
    for client in connected_clients:
        try:
            await client.send_text(message)
        except Exception:
            disconnected.append(client)
    for client in disconnected:
        connected_clients.remove(client)

# ── Pipeline loop ──────────────────────────────────────────
async def run_pipeline():
    """Main pipeline loop — runs continuously"""
    print("Pipeline loop started")

    # Demo sequence
    sequence = [
        (0, 8), (1, 8), (2, 8),
        (0, 5), (1, 5), (2, 5),
        (0, 6)
    ]
    seq_idx = 0
    epoch_in_state = 0

    while pipeline_state["running"]:
        loop_start = time.time()

        # Get current state from sequence
        state, duration = sequence[seq_idx]

        # Step 1 — Generate EEG epoch
        epoch = generate_eeg_epoch(state)

        # Step 2 — Extract features
        features = extract_features(epoch)
        features_scaled = components['scaler'].transform(
            features.reshape(1, -1)
        )

        # Step 3 — Classify
        probs = components['classifier'].predict_proba(
            features_scaled
        )[0]
        predicted = int(np.argmax(probs))
        confidence = float(probs[predicted])

        # Step 4 — Update latent
        latent = update_latent(probs)
        prompt = latent_to_prompt(latent)

        # Step 5 — Generate image
        t_gen = time.time()
        image = components['pipe'](
            prompt=prompt,
            num_inference_steps=4,
            guidance_scale=0,
            height=512,
            width=512
        ).images[0]
        gen_time = time.time() - t_gen

        # Step 6 — Convert to base64
        img_b64 = image_to_base64(image)

        # Update global state
        total_time = time.time() - loop_start
        pipeline_state.update({
            "current_state": STATE_NAMES[state],
            "predicted_state": STATE_NAMES[predicted],
            "confidence": round(confidence * 100, 1),
            "probabilities": [round(float(p)*100, 1) for p in probs],
            "latent_vector": [round(float(x), 3) for x in latent],
            "prompt": prompt,
            "epoch_count": pipeline_state["epoch_count"] + 1,
            "current_image_b64": img_b64,
            "generation_time": round(gen_time, 2),
            "total_latency": round(total_time, 2)
        })

        # Broadcast to all browsers
        await broadcast({
            "type": "update",
            "state": STATE_NAMES[state],
            "predicted": STATE_NAMES[predicted],
            "confidence": round(confidence * 100, 1),
            "probabilities": {
                "CALM": round(float(probs[0])*100, 1),
                "FOCUSED": round(float(probs[1])*100, 1),
                "AROUSED": round(float(probs[2])*100, 1)
            },
            "latent": {
                "energy": round(float(latent[0]), 3),
                "calm": round(float(latent[1]), 3),
                "complexity": round(float(latent[2]), 3),
                "warmth": round(float(latent[3]), 3),
                "motion": round(float(latent[4]), 3),
                "darkness": round(float(latent[5]), 3),
                "organic": round(float(latent[6]), 3),
                "chaos": round(float(latent[7]), 3)
            },
            "image": img_b64,
            "generation_time": round(gen_time, 2),
            "epoch": pipeline_state["epoch_count"]
        })

        print(f"Epoch {pipeline_state['epoch_count']:03d} | "
              f"State: {STATE_NAMES[state]:8s} | "
              f"Predicted: {STATE_NAMES[predicted]:8s} | "
              f"Conf: {confidence*100:.0f}% | "
              f"Gen: {gen_time:.2f}s")

        # Advance sequence
        epoch_in_state += 1
        if epoch_in_state >= duration:
            epoch_in_state = 0
            seq_idx = (seq_idx + 1) % len(sequence)

        # Small pause to prevent overloading
        await asyncio.sleep(0.1)

# ── API Routes ─────────────────────────────────────────────
@app.get("/")
async def root():
    return {"message": "Mnemosyne API running",
            "status": "online",
            "version": "1.0.0"}

@app.get("/status")
async def status():
    return {
        "running": pipeline_state["running"],
        "epoch_count": pipeline_state["epoch_count"],
        "current_state": pipeline_state["current_state"],
        "confidence": pipeline_state["confidence"],
        "clients_connected": len(connected_clients)
    }

@app.post("/start")
async def start_pipeline():
    """Start the brain-to-image pipeline"""
    if pipeline_state["running"]:
        return {"message": "Pipeline already running"}

    load_components()
    pipeline_state["running"] = True
    pipeline_state["epoch_count"] = 0

    # Run pipeline in background
    asyncio.create_task(run_pipeline())

    return {"message": "Pipeline started",
            "status": "running"}

@app.post("/stop")
async def stop_pipeline():
    """Stop the pipeline"""
    pipeline_state["running"] = False
    return {"message": "Pipeline stopped"}

@app.get("/state")
async def get_state():
    """Get current brain state"""
    return {
        "state": pipeline_state["current_state"],
        "confidence": pipeline_state["confidence"],
        "latent": pipeline_state["latent_vector"],
        "epoch": pipeline_state["epoch_count"]
    }

@app.websocket("/ws/brain")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint — browser connects here"""
    await websocket.accept()
    connected_clients.append(websocket)
    print(f"Browser connected. Total clients: {len(connected_clients)}")

    try:
        # Send current state immediately on connect
        await websocket.send_text(json.dumps({
            "type": "connected",
            "message": "Mnemosyne neural link active",
            "state": pipeline_state["current_state"]
        }))

        # Keep connection alive
        while True:
            await asyncio.sleep(1)

    except WebSocketDisconnect:
        connected_clients.remove(websocket)
        print(f"Browser disconnected. "
              f"Clients: {len(connected_clients)}")

# ── Run server ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("MNEMOSYNE BACKEND SERVER")
    print("=" * 50)
    print("Starting on http://localhost:8000")
    print("WebSocket: ws://localhost:8000/ws/brain")
    print("Start pipeline: POST /start")
    print("Stop pipeline:  POST /stop")
    print("Status:         GET  /status")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
