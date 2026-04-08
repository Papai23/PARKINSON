"""
=============================================================================
 Parkinson's Disease Detection — Flask Web Application Backend
=============================================================================
 Install:  pip install flask
 Run:      python app.py
 Open:     http://localhost:5000
=============================================================================
"""

import os
import pickle
import tempfile
import warnings
import numpy as np
warnings.filterwarnings("ignore")

from flask import Flask, request, jsonify, render_template_string, send_from_directory
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB max upload

MODEL_PATH    = "combined_model.pkl"
TARGET_SR     = 22050
FEATURE_NAMES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP",
    "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3",
    "Shimmer:APQ5", "MDVP:APQ", "Shimmer:DDA",
    "NHR", "HNR",
    "RPDE", "DFA", "spread1", "spread2", "D2", "PPE",
]

# ── Load model once at startup ────────────────────────────────────────────────
pipeline = None

def load_model():
    global pipeline
    if not os.path.exists(MODEL_PATH):
        print(f"[!] Model file '{MODEL_PATH}' not found.")
        print(f"    Run: python combined_pipeline.py --train")
        return False
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)
    print(f"[+] Model loaded ← '{MODEL_PATH}'")
    return True


# ── Audio utilities ───────────────────────────────────────────────────────────

def resample_audio(data: np.ndarray, orig_sr: int,
                   target_sr: int = TARGET_SR) -> np.ndarray:
    if orig_sr == target_sr:
        return data
    g    = gcd(target_sr, orig_sr)
    up   = target_sr // g
    down = orig_sr   // g
    resampled = resample_poly(data.astype(np.float64), up, down)
    return np.clip(resampled, -32768, 32767).astype(np.int16)


def process_audio_bytes(audio_bytes: bytes, suffix: str = ".wav") -> str:
    """Save audio bytes to a temp WAV file (resampled to 22050 Hz). Returns path."""
    # Write raw bytes to temp file
    tmp_in = tempfile.mktemp(suffix=suffix)
    with open(tmp_in, "wb") as f:
        f.write(audio_bytes)

    # Read and resample
    try:
        sr, data = wavfile.read(tmp_in)
    except Exception as e:
        os.unlink(tmp_in)
        raise ValueError(f"Could not read audio file: {e}")

    # Stereo → mono
    if data.ndim == 2:
        data = data.mean(axis=1).astype(data.dtype)

    # Resample if needed
    if sr != TARGET_SR:
        data = resample_audio(data, sr, TARGET_SR)

    # Save resampled WAV
    tmp_out = tempfile.mktemp(suffix=".wav")
    wavfile.write(tmp_out, TARGET_SR, data)
    os.unlink(tmp_in)
    return tmp_out


# ── Prediction logic ──────────────────────────────────────────────────────────

def run_prediction(wav_path: str) -> dict:
    from parkinson_feature_extractor import extract_features

    if pipeline is None:
        raise RuntimeError("Model not loaded. Run --train first.")

    model     = pipeline["model"]
    scaler    = pipeline["scaler"]
    threshold = pipeline.get("threshold", 0.65)

    feats = extract_features(wav_path, verbose=False)
    fv    = feats["feature_vector"].reshape(1, -1)
    fv_s  = scaler.transform(fv)

    prob  = float(model.predict_proba(fv_s)[0, 1])
    pct   = round(prob * 100, 2)
    pred  = "Parkinson's Disease" if prob >= threshold else "Healthy"

    dist  = abs(prob - threshold)
    conf  = "High" if dist >= 0.30 else ("Moderate" if dist >= 0.15 else "Low")

    if pct >= 85:   risk = "Very High"
    elif pct >= 65: risk = "High"
    elif pct >= 45: risk = "Moderate"
    elif pct >= 25: risk = "Low"
    else:           risk = "Very Low"

    # Feature values (for chart)
    feature_values = {k: round(float(v), 6)
                      for k, v in zip(FEATURE_NAMES, feats["feature_vector"])}

    # Feature contributions
    contrib = {}
    for i, name in enumerate(FEATURE_NAMES):
        fv_mod       = fv_s.copy()
        fv_mod[0, i] = 0.0
        p_mod        = float(model.predict_proba(fv_mod)[0, 1])
        contrib[name] = round(prob - p_mod, 4)

    # Sort contributions
    sorted_contrib = dict(
        sorted(contrib.items(), key=lambda x: abs(x[1]), reverse=True)
    )

    return {
        "prediction":   pred,
        "probability":  round(prob, 4),
        "percentage":   pct,
        "risk_level":   risk,
        "confidence":   conf,
        "threshold":    threshold,
        "features":     feature_values,
        "contributions": sorted_contrib,
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE,
                                  model_loaded=pipeline is not None)


@app.route("/api/predict", methods=["POST"])
def predict():
    tmp_path = None
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file received"}), 400

        audio_file = request.files["audio"]
        audio_bytes = audio_file.read()

        if len(audio_bytes) == 0:
            return jsonify({"error": "Empty audio file"}), 400

        # Determine suffix
        fname  = audio_file.filename or "audio.wav"
        suffix = os.path.splitext(fname)[1].lower() or ".wav"

        # Process audio
        tmp_path = process_audio_bytes(audio_bytes, suffix=suffix)

        # Run prediction
        result = run_prediction(tmp_path)
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.route("/api/status")
def status():
    return jsonify({
        "model_loaded": pipeline is not None,
        "model_path":   MODEL_PATH,
        "target_sr":    TARGET_SR,
    })


# ── HTML Template ─────────────────────────────────────────────────────────────

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NeuroVoice — Parkinson's Detection</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:        #0a0e17;
    --surface:   #111827;
    --surface2:  #1a2235;
    --border:    #1e2d45;
    --accent:    #3b82f6;
    --accent2:   #06b6d4;
    --danger:    #ef4444;
    --warn:      #f59e0b;
    --success:   #10b981;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --glow:      rgba(59,130,246,0.15);
  }

  * { margin:0; padding:0; box-sizing:border-box; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* Background grid */
  body::before {
    content: '';
    position: fixed; inset: 0;
    background-image:
      linear-gradient(rgba(59,130,246,0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(59,130,246,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
  }

  .container {
    max-width: 1100px;
    margin: 0 auto;
    padding: 0 24px;
    position: relative;
    z-index: 1;
  }

  /* Header */
  header {
    padding: 32px 0 24px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 48px;
  }

  .header-inner {
    display: flex;
    align-items: center;
    gap: 16px;
  }

  .logo-icon {
    width: 44px; height: 44px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
    flex-shrink: 0;
  }

  .logo-text h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 26px;
    background: linear-gradient(90deg, #e2e8f0, var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
  }

  .logo-text p {
    font-size: 12px;
    color: var(--muted);
    font-family: 'DM Mono', monospace;
    letter-spacing: 1px;
    text-transform: uppercase;
  }

  .model-badge {
    margin-left: auto;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 12px;
    font-family: 'DM Mono', monospace;
    border: 1px solid;
  }

  .model-badge.loaded {
    background: rgba(16,185,129,0.1);
    border-color: rgba(16,185,129,0.3);
    color: var(--success);
  }

  .model-badge.not-loaded {
    background: rgba(239,68,68,0.1);
    border-color: rgba(239,68,68,0.3);
    color: var(--danger);
  }

  /* Layout */
  .main-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
    margin-bottom: 32px;
  }

  @media (max-width: 768px) {
    .main-grid { grid-template-columns: 1fr; }
  }

  /* Cards */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.3s;
  }

  .card:hover { border-color: rgba(59,130,246,0.3); }

  .card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    opacity: 0.4;
  }

  .card-title {
    font-size: 11px;
    font-family: 'DM Mono', monospace;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .card-title::before {
    content: '';
    display: inline-block;
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--accent);
  }

  /* Tabs */
  .tabs {
    display: flex;
    gap: 4px;
    background: var(--surface2);
    padding: 4px;
    border-radius: 10px;
    margin-bottom: 24px;
  }

  .tab {
    flex: 1;
    padding: 10px;
    border: none;
    border-radius: 8px;
    background: transparent;
    color: var(--muted);
    font-family: 'DM Sans', sans-serif;
    font-size: 14px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.2s;
  }

  .tab.active {
    background: var(--surface);
    color: var(--text);
    box-shadow: 0 1px 6px rgba(0,0,0,0.3);
  }

  /* Record button */
  .record-area {
    text-align: center;
    padding: 20px 0;
  }

  .record-btn {
    width: 88px; height: 88px;
    border-radius: 50%;
    border: 2px solid var(--border);
    background: var(--surface2);
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 32px;
    transition: all 0.3s;
    position: relative;
    margin-bottom: 16px;
  }

  .record-btn:hover {
    border-color: var(--accent);
    box-shadow: 0 0 24px var(--glow);
    transform: scale(1.05);
  }

  .record-btn.recording {
    border-color: var(--danger);
    background: rgba(239,68,68,0.1);
    animation: pulse-ring 1.5s ease-out infinite;
  }

  @keyframes pulse-ring {
    0%   { box-shadow: 0 0 0 0 rgba(239,68,68,0.4); }
    70%  { box-shadow: 0 0 0 20px rgba(239,68,68,0); }
    100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
  }

  .record-label {
    font-size: 13px;
    color: var(--muted);
    font-family: 'DM Mono', monospace;
  }

  .timer {
    font-size: 28px;
    font-family: 'DM Mono', monospace;
    color: var(--danger);
    margin: 8px 0;
    display: none;
  }

  .timer.visible { display: block; }

  /* Audio preview */
  .audio-preview {
    margin-top: 16px;
    display: none;
  }

  .audio-preview.visible { display: block; }

  audio {
    width: 100%;
    height: 36px;
    border-radius: 8px;
    margin-bottom: 12px;
  }

  /* Upload area */
  .upload-area {
    border: 2px dashed var(--border);
    border-radius: 12px;
    padding: 40px 20px;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s;
    position: relative;
  }

  .upload-area:hover,
  .upload-area.drag-over {
    border-color: var(--accent);
    background: var(--glow);
  }

  .upload-area input {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
    width: 100%;
  }

  .upload-icon { font-size: 36px; margin-bottom: 12px; }

  .upload-area p {
    color: var(--muted);
    font-size: 13px;
    margin-top: 6px;
  }

  .upload-area strong {
    color: var(--accent);
    font-size: 15px;
  }

  .file-selected {
    margin-top: 12px;
    padding: 10px 14px;
    background: rgba(59,130,246,0.1);
    border: 1px solid rgba(59,130,246,0.3);
    border-radius: 8px;
    font-size: 13px;
    font-family: 'DM Mono', monospace;
    color: var(--accent2);
    display: none;
    word-break: break-all;
  }

  .file-selected.visible { display: block; }

  /* Analyze button */
  .analyze-btn {
    width: 100%;
    padding: 14px;
    border: none;
    border-radius: 10px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: white;
    font-family: 'DM Sans', sans-serif;
    font-size: 15px;
    font-weight: 600;
    cursor: pointer;
    margin-top: 16px;
    transition: all 0.3s;
    letter-spacing: 0.3px;
  }

  .analyze-btn:hover {
    opacity: 0.9;
    transform: translateY(-1px);
    box-shadow: 0 8px 24px rgba(59,130,246,0.3);
  }

  .analyze-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
    transform: none;
    box-shadow: none;
  }

  /* Instructions */
  .instructions {
    background: var(--surface2);
    border-radius: 10px;
    padding: 14px 16px;
    margin-top: 16px;
  }

  .instructions p {
    font-size: 12px;
    color: var(--muted);
    line-height: 1.7;
  }

  .instructions strong { color: var(--text); }

  /* Loading */
  .loading-overlay {
    display: none;
    position: fixed; inset: 0;
    background: rgba(10,14,23,0.85);
    backdrop-filter: blur(4px);
    z-index: 100;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 20px;
  }

  .loading-overlay.visible { display: flex; }

  .spinner {
    width: 48px; height: 48px;
    border: 3px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }

  @keyframes spin { to { transform: rotate(360deg); } }

  .loading-text {
    font-family: 'DM Mono', monospace;
    color: var(--muted);
    font-size: 14px;
  }

  /* Results section */
  .results-section {
    display: none;
    animation: fadeUp 0.5s ease;
  }

  .results-section.visible { display: block; }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  /* Result header card */
  .result-header {
    border-radius: 16px;
    padding: 32px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
    border: 1px solid;
  }

  .result-header.healthy {
    background: linear-gradient(135deg, rgba(16,185,129,0.08), rgba(6,182,212,0.05));
    border-color: rgba(16,185,129,0.25);
  }

  .result-header.parkinsons {
    background: linear-gradient(135deg, rgba(239,68,68,0.08), rgba(245,158,11,0.05));
    border-color: rgba(239,68,68,0.25);
  }

  .result-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    margin-bottom: 24px;
    flex-wrap: wrap;
    gap: 16px;
  }

  .result-label {
    font-size: 11px;
    font-family: 'DM Mono', monospace;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 6px;
  }

  .result-prediction {
    font-family: 'DM Serif Display', serif;
    font-size: 32px;
    line-height: 1.1;
  }

  .result-prediction.healthy { color: var(--success); }
  .result-prediction.parkinsons { color: var(--danger); }

  .result-meta {
    text-align: right;
  }

  .result-pct {
    font-family: 'DM Serif Display', serif;
    font-size: 52px;
    line-height: 1;
  }

  .result-pct.healthy { color: var(--success); }
  .result-pct.parkinsons { color: var(--danger); }

  .result-pct span {
    font-size: 20px;
    color: var(--muted);
    font-family: 'DM Sans', sans-serif;
  }

  /* Progress bar */
  .progress-track {
    height: 8px;
    background: var(--surface2);
    border-radius: 4px;
    overflow: hidden;
    margin-bottom: 20px;
  }

  .progress-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 1s ease;
    background: linear-gradient(90deg, var(--success), var(--warn), var(--danger));
  }

  /* Badges */
  .badges {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
  }

  .badge {
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
    border: 1px solid;
  }

  .badge-risk-veryhigh { background:rgba(239,68,68,0.1); border-color:rgba(239,68,68,0.3); color:var(--danger); }
  .badge-risk-high     { background:rgba(245,158,11,0.1); border-color:rgba(245,158,11,0.3); color:var(--warn); }
  .badge-risk-moderate { background:rgba(245,158,11,0.08); border-color:rgba(245,158,11,0.2); color:#fbbf24; }
  .badge-risk-low      { background:rgba(16,185,129,0.1); border-color:rgba(16,185,129,0.3); color:var(--success); }
  .badge-risk-verylow  { background:rgba(16,185,129,0.1); border-color:rgba(16,185,129,0.3); color:var(--success); }
  .badge-conf          { background:rgba(59,130,246,0.1); border-color:rgba(59,130,246,0.3); color:var(--accent); }
  .badge-thresh        { background:rgba(100,116,139,0.1); border-color:rgba(100,116,139,0.3); color:var(--muted); }

  /* Charts grid */
  .charts-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
    margin-bottom: 24px;
  }

  @media (max-width: 768px) {
    .charts-grid { grid-template-columns: 1fr; }
  }

  .chart-wrap {
    position: relative;
    height: 280px;
  }

  /* Contributions list */
  .contrib-list { display: flex; flex-direction: column; gap: 10px; }

  .contrib-item {
    display: flex;
    align-items: center;
    gap: 12px;
  }

  .contrib-name {
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    color: var(--muted);
    width: 160px;
    flex-shrink: 0;
  }

  .contrib-bar-track {
    flex: 1;
    height: 6px;
    background: var(--surface2);
    border-radius: 3px;
    overflow: hidden;
  }

  .contrib-bar-fill {
    height: 100%;
    border-radius: 3px;
    transition: width 0.8s ease;
  }

  .contrib-bar-fill.positive { background: var(--danger); }
  .contrib-bar-fill.negative { background: var(--success); }

  .contrib-val {
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    width: 64px;
    text-align: right;
    flex-shrink: 0;
  }

  .contrib-val.positive { color: var(--danger); }
  .contrib-val.negative { color: var(--success); }

  /* Disclaimer */
  .disclaimer {
    background: rgba(245,158,11,0.05);
    border: 1px solid rgba(245,158,11,0.2);
    border-radius: 10px;
    padding: 14px 18px;
    display: flex;
    gap: 10px;
    align-items: flex-start;
    margin-top: 24px;
    font-size: 13px;
    color: #fbbf24;
    line-height: 1.6;
  }

  .disclaimer .icon { flex-shrink: 0; font-size: 16px; }

  /* Error */
  .error-box {
    background: rgba(239,68,68,0.08);
    border: 1px solid rgba(239,68,68,0.3);
    border-radius: 10px;
    padding: 16px;
    color: var(--danger);
    font-size: 14px;
    display: none;
    margin-top: 12px;
  }

  .error-box.visible { display: block; }
</style>
</head>
<body>

<div class="container">
  <!-- Header -->
  <header>
    <div class="header-inner">
      <div class="logo-icon">🧠</div>
      <div class="logo-text">
        <h1>NeuroVoice</h1>
        <p>Parkinson's Voice Analysis System</p>
      </div>
      {% if model_loaded %}
        <div class="model-badge loaded">● Model Ready</div>
      {% else %}
        <div class="model-badge not-loaded">● Model Not Found</div>
      {% endif %}
    </div>
  </header>

  <!-- Input section -->
  <div class="main-grid">

    <!-- Record card -->
    <div class="card">
      <div class="card-title">Voice Input</div>

      <div class="tabs">
        <button class="tab active" onclick="switchTab('record')">🎙 Record</button>
        <button class="tab"        onclick="switchTab('upload')">📁 Upload</button>
      </div>

      <!-- Record tab -->
      <div id="tab-record">
        <div class="record-area">
          <button class="record-btn" id="recordBtn" onclick="toggleRecord()">🎙</button>
          <div class="timer" id="timer">00:00</div>
          <div class="record-label" id="recordLabel">Click to start recording</div>
        </div>
        <div class="audio-preview" id="audioPreview">
          <audio id="audioPlayback" controls></audio>
        </div>
        <button class="analyze-btn" id="analyzeRecordBtn" onclick="analyzeRecording()" disabled>
          Analyse Recording
        </button>
      </div>

      <!-- Upload tab -->
      <div id="tab-upload" style="display:none">
        <div class="upload-area" id="dropZone">
          <input type="file" id="fileInput" accept=".wav,.mp3,.ogg,.webm,.m4a"
                 onchange="handleFileSelect(this)">
          <div class="upload-icon">🎵</div>
          <strong>Drop WAV file here</strong>
          <p>or click to browse</p>
          <p style="margin-top:4px; font-size:11px;">Supports WAV · MP3 · OGG · M4A</p>
        </div>
        <div class="file-selected" id="fileSelected"></div>
        <button class="analyze-btn" id="analyzeUploadBtn" onclick="analyzeUpload()" disabled>
          Analyse File
        </button>
      </div>

      <div class="error-box" id="errorBox"></div>
    </div>

    <!-- Instructions card -->
    <div class="card">
      <div class="card-title">Instructions</div>
      <div class="instructions" style="margin-bottom:16px;">
        <p>
          <strong>For best results:</strong><br>
          • Say a sustained <strong>"aaah"</strong> vowel sound<br>
          • Hold it steady for <strong>5–10 seconds</strong><br>
          • Record in a <strong>quiet room</strong><br>
          • Keep your mouth <strong>6–8 inches</strong> from the mic<br>
          • Breathe naturally before recording
        </p>
      </div>
      <div class="instructions">
        <p>
          <strong>About the model:</strong><br>
          • Trained on <strong>276 voice samples</strong><br>
          • UCI Parkinson's dataset + real voice recordings<br>
          • Uses <strong>22 acoustic voice features</strong><br>
          • XGBoost classifier with balanced training<br>
          • Decision threshold: <strong>0.65</strong>
        </p>
      </div>
    </div>
  </div>

  <!-- Results -->
  <div class="results-section" id="resultsSection">

    <!-- Result header -->
    <div class="result-header" id="resultHeader">
      <div class="result-top">
        <div>
          <div class="result-label">Diagnosis Result</div>
          <div class="result-prediction" id="resultPrediction">—</div>
        </div>
        <div class="result-meta">
          <div class="result-label">Parkinson's Risk</div>
          <div class="result-pct" id="resultPct">—<span>%</span></div>
        </div>
      </div>
      <div class="progress-track">
        <div class="progress-fill" id="progressFill" style="width:0%"></div>
      </div>
      <div class="badges" id="resultBadges"></div>
    </div>

    <!-- Charts -->
    <div class="charts-grid">
      <div class="card">
        <div class="card-title">Feature Contributions</div>
        <div class="contrib-list" id="contribList"></div>
      </div>
      <div class="card">
        <div class="card-title">Voice Feature Radar</div>
        <div class="chart-wrap">
          <canvas id="radarChart"></canvas>
        </div>
      </div>
    </div>

    <div class="card" style="margin-bottom:24px;">
      <div class="card-title">All 22 Extracted Features</div>
      <div class="chart-wrap" style="height:240px;">
        <canvas id="barChart"></canvas>
      </div>
    </div>

    <div class="disclaimer">
      <span class="icon">⚠️</span>
      <span>This tool is for <strong>research and educational purposes only</strong>.
      It is not a certified medical device and must not be used as a substitute
      for professional medical diagnosis. Always consult a qualified neurologist.</span>
    </div>
  </div>
</div>

<!-- Loading overlay -->
<div class="loading-overlay" id="loadingOverlay">
  <div class="spinner"></div>
  <div class="loading-text" id="loadingText">Extracting voice features…</div>
</div>

<script>
// ── State ───────────────────────────────────────────────────────────────────
let mediaRecorder = null;
let audioChunks   = [];
let recordedBlob  = null;
let uploadedFile  = null;
let timerInterval = null;
let seconds       = 0;
let radarChart    = null;
let barChart      = null;

// ── Tab switching ────────────────────────────────────────────────────────────
function switchTab(tab) {
  document.querySelectorAll('.tab').forEach((t,i) => {
    t.classList.toggle('active', (tab==='record'&&i===0)||(tab==='upload'&&i===1));
  });
  document.getElementById('tab-record').style.display = tab==='record' ? 'block' : 'none';
  document.getElementById('tab-upload').style.display = tab==='upload' ? 'block' : 'none';
  hideError();
}

// ── Recording ────────────────────────────────────────────────────────────────
async function toggleRecord() {
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    stopRecording();
  } else {
    await startRecording();
  }
}

async function startRecording() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioChunks  = [];
    mediaRecorder = new MediaRecorder(stream);

    mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
    mediaRecorder.onstop = () => {
      recordedBlob = new Blob(audioChunks, { type: 'audio/wav' });
      const url = URL.createObjectURL(recordedBlob);
      document.getElementById('audioPlayback').src = url;
      document.getElementById('audioPreview').classList.add('visible');
      document.getElementById('analyzeRecordBtn').disabled = false;
      stream.getTracks().forEach(t => t.stop());
    };

    mediaRecorder.start();
    document.getElementById('recordBtn').classList.add('recording');
    document.getElementById('recordBtn').textContent = '⏹';
    document.getElementById('recordLabel').textContent = 'Recording… click to stop';

    // Timer
    seconds = 0;
    document.getElementById('timer').classList.add('visible');
    timerInterval = setInterval(() => {
      seconds++;
      const m = String(Math.floor(seconds/60)).padStart(2,'0');
      const s = String(seconds % 60).padStart(2,'0');
      document.getElementById('timer').textContent = `${m}:${s}`;
    }, 1000);

  } catch(e) {
    showError('Microphone access denied. Please allow microphone access in your browser.');
  }
}

function stopRecording() {
  if (mediaRecorder) mediaRecorder.stop();
  clearInterval(timerInterval);
  document.getElementById('recordBtn').classList.remove('recording');
  document.getElementById('recordBtn').textContent = '🎙';
  document.getElementById('recordLabel').textContent = 'Recording complete — click to re-record';
  document.getElementById('timer').classList.remove('visible');
}

// ── File upload ───────────────────────────────────────────────────────────────
function handleFileSelect(input) {
  if (input.files && input.files[0]) {
    uploadedFile = input.files[0];
    const el = document.getElementById('fileSelected');
    el.textContent = '📎 ' + uploadedFile.name + '  (' + (uploadedFile.size/1024).toFixed(1) + ' KB)';
    el.classList.add('visible');
    document.getElementById('analyzeUploadBtn').disabled = false;
    hideError();
  }
}

// Drag and drop
const dropZone = document.getElementById('dropZone');
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) {
    uploadedFile = file;
    const el = document.getElementById('fileSelected');
    el.textContent = '📎 ' + file.name + '  (' + (file.size/1024).toFixed(1) + ' KB)';
    el.classList.add('visible');
    document.getElementById('analyzeUploadBtn').disabled = false;
  }
});

// ── Analyse ───────────────────────────────────────────────────────────────────
async function analyzeRecording() {
  if (!recordedBlob) return showError('No recording found. Please record first.');
  await sendForPrediction(recordedBlob, 'recording.wav');
}

async function analyzeUpload() {
  if (!uploadedFile) return showError('No file selected. Please upload a file.');
  await sendForPrediction(uploadedFile, uploadedFile.name);
}

async function sendForPrediction(blob, filename) {
  hideError();
  showLoading('Extracting 22 voice features…');

  const formData = new FormData();
  formData.append('audio', blob, filename);

  try {
    const res  = await fetch('/api/predict', { method:'POST', body: formData });
    const data = await res.json();

    if (!res.ok || data.error) {
      throw new Error(data.error || 'Prediction failed');
    }

    hideLoading();
    showResults(data);
  } catch(e) {
    hideLoading();
    showError('Error: ' + e.message);
  }
}

// ── Render results ────────────────────────────────────────────────────────────
function showResults(data) {
  const isHealthy = data.prediction === 'Healthy';
  const cls       = isHealthy ? 'healthy' : 'parkinsons';

  // Header
  const header = document.getElementById('resultHeader');
  header.className = 'result-header ' + cls;

  document.getElementById('resultPrediction').textContent  = data.prediction;
  document.getElementById('resultPrediction').className    = 'result-prediction ' + cls;
  document.getElementById('resultPct').className           = 'result-pct ' + cls;
  document.getElementById('resultPct').innerHTML           = data.percentage + '<span>%</span>';

  // Progress bar
  setTimeout(() => {
    document.getElementById('progressFill').style.width = data.percentage + '%';
  }, 100);

  // Badges
  const riskKey = data.risk_level.toLowerCase().replace(' ','');
  document.getElementById('resultBadges').innerHTML = `
    <span class="badge badge-risk-${riskKey}">Risk: ${data.risk_level}</span>
    <span class="badge badge-conf">Confidence: ${data.confidence}</span>
    <span class="badge badge-thresh">Threshold: ${(data.threshold*100).toFixed(0)}%</span>
  `;

  // Contributions
  const contribList = document.getElementById('contribList');
  contribList.innerHTML = '';
  const entries    = Object.entries(data.contributions).slice(0, 10);
  const maxAbs     = Math.max(...entries.map(([,v]) => Math.abs(v)), 0.001);

  entries.forEach(([name, val]) => {
    const pct  = (Math.abs(val) / maxAbs * 100).toFixed(1);
    const pos  = val > 0;
    const dir  = pos ? '↑' : '↓';
    const cls2 = pos ? 'positive' : 'negative';
    contribList.innerHTML += `
      <div class="contrib-item">
        <div class="contrib-name">${name}</div>
        <div class="contrib-bar-track">
          <div class="contrib-bar-fill ${cls2}" style="width:${pct}%"></div>
        </div>
        <div class="contrib-val ${cls2}">${dir} ${Math.abs(val).toFixed(4)}</div>
      </div>`;
  });

  // Radar chart (key features)
  const radarFeatures = [
    'MDVP:Fo(Hz)','MDVP:Jitter(%)','MDVP:Shimmer',
    'HNR','RPDE','DFA','PPE','D2'
  ];
  const radarVals = radarFeatures.map(f => {
    const v = data.features[f] || 0;
    return Math.min(Math.abs(v), 1);
  });

  if (radarChart) radarChart.destroy();
  radarChart = new Chart(document.getElementById('radarChart'), {
    type: 'radar',
    data: {
      labels: radarFeatures.map(f => f.replace('MDVP:','')),
      datasets: [{
        label: 'Voice Profile',
        data: radarVals,
        backgroundColor: isHealthy
          ? 'rgba(16,185,129,0.15)'
          : 'rgba(239,68,68,0.15)',
        borderColor: isHealthy ? '#10b981' : '#ef4444',
        borderWidth: 2,
        pointBackgroundColor: isHealthy ? '#10b981' : '#ef4444',
        pointRadius: 4,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        r: {
          grid:      { color: 'rgba(255,255,255,0.05)' },
          angleLines:{ color: 'rgba(255,255,255,0.05)' },
          ticks:     { display: false },
          pointLabels: {
            color: '#64748b',
            font: { size: 11, family: 'DM Mono' }
          }
        }
      }
    }
  });

  // Bar chart (all 22 features normalised)
  const featNames = Object.keys(data.features);
  const featVals  = Object.values(data.features).map(v =>
    Math.min(Math.abs(parseFloat(v)), 1)
  );

  if (barChart) barChart.destroy();
  barChart = new Chart(document.getElementById('barChart'), {
    type: 'bar',
    data: {
      labels: featNames.map(f => f.replace('MDVP:','').replace('Shimmer:','').replace('Jitter:','')),
      datasets: [{
        label: 'Feature Value (normalised)',
        data: featVals,
        backgroundColor: featVals.map((v,i) => {
          const c = data.contributions[featNames[i]] || 0;
          return c > 0.01 ? 'rgba(239,68,68,0.6)'
               : c < -0.01 ? 'rgba(16,185,129,0.6)'
               : 'rgba(59,130,246,0.4)';
        }),
        borderRadius: 4,
        borderSkipped: false,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => {
              const orig = Object.values(data.features)[ctx.dataIndex];
              return ' Raw value: ' + parseFloat(orig).toFixed(6);
            }
          }
        }
      },
      scales: {
        x: {
          ticks: { color:'#64748b', font:{ size:9, family:'DM Mono' }, maxRotation:45 },
          grid:  { color:'rgba(255,255,255,0.03)' }
        },
        y: {
          ticks: { color:'#64748b', font:{ size:10 } },
          grid:  { color:'rgba(255,255,255,0.05)' }
        }
      }
    }
  });

  document.getElementById('resultsSection').classList.add('visible');
  document.getElementById('resultsSection').scrollIntoView({ behavior:'smooth', block:'start' });
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function showLoading(msg) {
  document.getElementById('loadingText').textContent = msg;
  document.getElementById('loadingOverlay').classList.add('visible');
}
function hideLoading() {
  document.getElementById('loadingOverlay').classList.remove('visible');
}
function showError(msg) {
  const el = document.getElementById('errorBox');
  el.textContent = '⚠ ' + msg;
  el.classList.add('visible');
}
function hideError() {
  document.getElementById('errorBox').classList.remove('visible');
}
</script>
</body>
</html>"""


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "═" * 55)
    print("  NeuroVoice — Parkinson's Detection Web App")
    print("═" * 55)
    load_model()
    print("\n[+] Starting server → http://localhost:5000")
    print("    Press Ctrl+C to stop\n")
    app.run(debug=False, host="0.0.0.0", port=5000)