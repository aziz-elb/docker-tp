"""
predict/main.py — API FastAPI pour la prédiction du cancer du côlon.
Charge le modèle depuis le volume partagé /model et expose :
  - GET  /        → Interface HTML interactive
  - GET  /health  → Statut de l'API
  - GET  /info    → Métadonnées du modèle
  - POST /predict → Prédiction JSON
"""

import os
import json
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# ─────────────────────────────────────────────
# CHARGEMENT DU MODÈLE (depuis volume partagé)
# ─────────────────────────────────────────────
MODEL_DIR = os.getenv("MODEL_DIR", "/app/model")

def load_artifacts():
    try:
        with open(f"{MODEL_DIR}/model.pkl",         "rb") as f: model  = pickle.load(f)
        with open(f"{MODEL_DIR}/scaler.pkl",        "rb") as f: scaler = pickle.load(f)
        with open(f"{MODEL_DIR}/label_encoder.pkl", "rb") as f: le     = pickle.load(f)
        with open(f"{MODEL_DIR}/metadata.json",      "r") as f: meta   = json.load(f)
        return model, scaler, le, meta
    except FileNotFoundError as e:
        raise RuntimeError(f"❌ Artefact introuvable : {e}. Le conteneur train a-t-il tourné ?")

model, scaler, le, metadata = load_artifacts()
GENES = metadata["selected_genes"]

# ─────────────────────────────────────────────
# APP FASTAPI
# ─────────────────────────────────────────────
app = FastAPI(
    title="🧬 Colon Cancer Predictor",
    description="Régression logistique sur les 6 meilleurs gènes du dataset colon cancer.",
    version="1.0.0"
)

# ── Schémas Pydantic ──────────────────────────
class PredictRequest(BaseModel):
    genes: Dict[str, float]

class PredictResponse(BaseModel):
    prediction:   str
    probabilities: Dict[str, float]
    confidence:   float
    model_accuracy: float

# ── Routes ───────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "genes_loaded": GENES}

@app.get("/info")
def info():
    return metadata

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    missing = [g for g in GENES if g not in req.genes]
    if missing:
        raise HTTPException(status_code=422, detail=f"Gènes manquants : {missing}")

    X = np.array([[req.genes[g] for g in GENES]])
    X_scaled = scaler.transform(X)

    pred   = model.predict(X_scaled)[0]
    probas = model.predict_proba(X_scaled)[0]
    label  = le.inverse_transform([pred])[0]

    proba_dict = {cls: round(float(p), 4) for cls, p in zip(le.classes_, probas)}
    confidence = round(float(probas.max()), 4)

    return PredictResponse(
        prediction    = label,
        probabilities = proba_dict,
        confidence    = confidence,
        model_accuracy= metadata["accuracy"]
    )

# ── Interface HTML ────────────────────────────
@app.get("/", response_class=HTMLResponse)
def index():
    gene_fields = "\n".join([
        f"""
        <div class="field">
          <label for="{g}">{g}</label>
          <input type="number" id="{g}" name="{g}" step="any" placeholder="ex: 1200.0" required>
        </div>"""
        for g in GENES
    ])

    genes_js = json.dumps(GENES)

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>🧬 Colon Cancer Predictor</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Segoe UI', system-ui, sans-serif;
      background: #0f1117;
      color: #e2e8f0;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 2rem;
    }}
    .container {{
      width: 100%;
      max-width: 680px;
    }}
    header {{
      text-align: center;
      margin-bottom: 2rem;
    }}
    header h1 {{
      font-size: 2rem;
      font-weight: 700;
      background: linear-gradient(135deg, #60a5fa, #a78bfa);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
    }}
    header p {{
      margin-top: .5rem;
      color: #94a3b8;
      font-size: .95rem;
    }}
    .card {{
      background: #1e2130;
      border: 1px solid #2d3148;
      border-radius: 1rem;
      padding: 2rem;
      margin-bottom: 1.5rem;
    }}
    .card h2 {{
      font-size: 1.1rem;
      font-weight: 600;
      color: #a78bfa;
      margin-bottom: 1.2rem;
      display: flex;
      align-items: center;
      gap: .5rem;
    }}
    .fields-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1rem;
    }}
    .field label {{
      display: block;
      font-size: .82rem;
      color: #94a3b8;
      margin-bottom: .35rem;
      font-weight: 500;
      letter-spacing: .03em;
    }}
    .field input {{
      width: 100%;
      background: #0f1117;
      border: 1px solid #3d4268;
      border-radius: .5rem;
      padding: .65rem .9rem;
      color: #e2e8f0;
      font-size: .95rem;
      transition: border-color .2s;
    }}
    .field input:focus {{
      outline: none;
      border-color: #60a5fa;
    }}
    .btn {{
      width: 100%;
      padding: .9rem;
      background: linear-gradient(135deg, #3b82f6, #7c3aed);
      border: none;
      border-radius: .7rem;
      color: white;
      font-size: 1.05rem;
      font-weight: 600;
      cursor: pointer;
      transition: opacity .2s, transform .1s;
      margin-top: .5rem;
    }}
    .btn:hover  {{ opacity: .9; transform: translateY(-1px); }}
    .btn:active {{ transform: translateY(0); }}
    .btn:disabled {{ opacity: .5; cursor: default; }}

    #result {{ display: none; }}
    .result-badge {{
      text-align: center;
      padding: 1.5rem;
      border-radius: .8rem;
      margin-bottom: 1rem;
    }}
    .badge-abnormal {{
      background: rgba(239,68,68,.15);
      border: 1.5px solid #ef4444;
    }}
    .badge-normal {{
      background: rgba(34,197,94,.15);
      border: 1.5px solid #22c55e;
    }}
    .badge-label {{
      font-size: 1.6rem;
      font-weight: 700;
    }}
    .abnormal-text {{ color: #f87171; }}
    .normal-text   {{ color: #4ade80; }}
    .badge-sub {{ font-size: .88rem; color: #94a3b8; margin-top: .3rem; }}

    .probas {{ display: flex; flex-direction: column; gap: .7rem; margin-top: 1rem; }}
    .proba-row {{ display: flex; flex-direction: column; gap: .3rem; }}
    .proba-label {{ display: flex; justify-content: space-between; font-size: .87rem; }}
    .proba-bar-bg {{
      height: 10px; background: #0f1117; border-radius: 999px; overflow: hidden;
    }}
    .proba-bar {{ height: 100%; border-radius: 999px; transition: width .5s ease; }}
    .bar-abnormal {{ background: #ef4444; }}
    .bar-normal   {{ background: #22c55e; }}

    .metrics {{ display: grid; grid-template-columns: 1fr 1fr; gap: .7rem; margin-top: 1rem; }}
    .metric {{
      background: #0f1117; border: 1px solid #2d3148;
      border-radius: .6rem; padding: .8rem 1rem; text-align: center;
    }}
    .metric-val {{ font-size: 1.3rem; font-weight: 700; color: #60a5fa; }}
    .metric-lbl {{ font-size: .78rem; color: #64748b; margin-top: .2rem; }}

    .error-box {{
      background: rgba(239,68,68,.12);
      border: 1px solid #ef4444;
      border-radius: .6rem;
      padding: 1rem;
      color: #f87171;
      font-size: .9rem;
    }}
    .spinner {{
      display: inline-block; width: 18px; height: 18px;
      border: 2.5px solid rgba(255,255,255,.3);
      border-top-color: white;
      border-radius: 50%;
      animation: spin .7s linear infinite;
      vertical-align: middle; margin-right: .5rem;
    }}
    @keyframes spin {{ to {{ transform: rotate(360deg); }} }}

    footer {{
      text-align: center;
      color: #475569;
      font-size: .8rem;
      margin-top: 1.5rem;
    }}
  </style>
</head>
<body>
<div class="container">
  <header>
    <h1>🧬 Colon Cancer Predictor</h1>
    <p>Régression Logistique · Top 6 Gènes · Dataset Colon Cancer</p>
  </header>

  <div class="card">
    <h2>📋 Valeurs d'Expression des Gènes</h2>
    <div class="fields-grid">
      {gene_fields}
    </div>
    <button class="btn" onclick="predict()" id="btn-predict">
      🔮 Lancer la Prédiction
    </button>
  </div>

  <div class="card" id="result">
    <h2>📊 Résultat</h2>
    <div id="result-content"></div>
  </div>

  <footer>
    API FastAPI · Modèle chargé depuis le volume Docker partagé <code>/app/model</code>
    · Accuracy du modèle : <strong>{metadata['accuracy']:.2%}</strong>
    · ROC-AUC : <strong>{metadata['roc_auc']:.4f}</strong>
  </footer>
</div>

<script>
const GENES = {genes_js};

async function predict() {{
  const btn = document.getElementById('btn-predict');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Analyse en cours…';

  const genes = {{}};
  let valid = true;
  for (const g of GENES) {{
    const val = parseFloat(document.getElementById(g).value);
    if (isNaN(val)) {{ valid = false; break; }}
    genes[g] = val;
  }}

  const resultDiv  = document.getElementById('result');
  const contentDiv = document.getElementById('result-content');
  resultDiv.style.display = 'block';

  if (!valid) {{
    contentDiv.innerHTML = '<div class="error-box">⚠️ Veuillez remplir tous les champs avec des valeurs numériques.</div>';
    btn.disabled = false;
    btn.innerHTML = '🔮 Lancer la Prédiction';
    return;
  }}

  try {{
    const resp = await fetch('/predict', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{ genes }})
    }});

    if (!resp.ok) {{
      const err = await resp.json();
      contentDiv.innerHTML = `<div class="error-box">❌ Erreur : ${{err.detail}}</div>`;
      return;
    }}

    const data = await resp.json();
    const isAbnormal = data.prediction === 'Abnormal';
    const badgeClass = isAbnormal ? 'badge-abnormal' : 'badge-normal';
    const textClass  = isAbnormal ? 'abnormal-text'  : 'normal-text';
    const emoji      = isAbnormal ? '⚠️' : '✅';
    const confPct    = (data.confidence * 100).toFixed(1);

    let probaRows = '';
    for (const [cls, prob] of Object.entries(data.probabilities)) {{
      const pct = (prob * 100).toFixed(1);
      const barClass = cls === 'Abnormal' ? 'bar-abnormal' : 'bar-normal';
      probaRows += `
        <div class="proba-row">
          <div class="proba-label">
            <span>${{cls}}</span><span>${{pct}}%</span>
          </div>
          <div class="proba-bar-bg">
            <div class="proba-bar ${{barClass}}" style="width:${{pct}}%"></div>
          </div>
        </div>`;
    }}

    contentDiv.innerHTML = `
      <div class="result-badge ${{badgeClass}}">
        <div class="badge-label ${{textClass}}">${{emoji}} ${{data.prediction.toUpperCase()}}</div>
        <div class="badge-sub">Confiance : ${{confPct}}%</div>
      </div>
      <div class="probas">${{probaRows}}</div>
      <div class="metrics">
        <div class="metric">
          <div class="metric-val">${{(data.model_accuracy * 100).toFixed(1)}}%</div>
          <div class="metric-lbl">Accuracy modèle</div>
        </div>
        <div class="metric">
          <div class="metric-val">${{(data.confidence * 100).toFixed(1)}}%</div>
          <div class="metric-lbl">Confiance prédiction</div>
        </div>
      </div>`;
  }} catch (e) {{
    contentDiv.innerHTML = `<div class="error-box">❌ Erreur réseau : ${{e.message}}</div>`;
  }} finally {{
    btn.disabled = false;
    btn.innerHTML = '🔮 Lancer la Prédiction';
  }}
}}
</script>
</body>
</html>"""
