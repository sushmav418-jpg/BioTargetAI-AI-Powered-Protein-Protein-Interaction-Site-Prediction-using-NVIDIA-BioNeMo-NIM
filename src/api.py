"""
BioTargetAI — Phase 3a: FastAPI Backend
========================================
Accepts a FASTA protein sequence, runs ESM-2 embeddings locally,
passes through the trained MLP classifier, and returns per-residue
interface predictions.

Run:
  pip install fastapi uvicorn transformers torch biopython
  uvicorn src.api:app --reload --port 8000

Endpoints:
  POST /predict        — main prediction endpoint
  GET  /health         — health check
  GET  /               — API info
"""

import os
import sys
import pickle
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────

CHECKPOINT_PATH = "./checkpoints/best_model.pt"
HF_MODEL_NAME   = "facebook/esm2_t33_650M_UR50D"
DEVICE          = torch.device("cpu")   # Gradio on HF Spaces = CPU
MAX_SEQ_LEN     = 1022
DECISION_THRESHOLD = 0.4

# ─────────────────────────────────────────────
# MODEL ARCHITECTURE (must match train.py)
# ─────────────────────────────────────────────

class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm   = nn.LayerNorm(out_dim)
        self.act    = nn.GELU()
        self.drop   = nn.Dropout(dropout)
        self.skip   = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.drop(self.linear(x)) + self.skip(x)))

class PPIPredictor(nn.Module):
    def __init__(self, input_dim=1280, hidden_dims=[512,256,128], dropout=0.3):
        super().__init__()
        dims = [input_dim] + hidden_dims
        self.blocks = nn.ModuleList([
            ResidualBlock(dims[i], dims[i+1], dropout)
            for i in range(len(dims)-1)
        ])
        self.head = nn.Linear(hidden_dims[-1], 1)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return torch.sigmoid(self.head(x).squeeze(-1))

# ─────────────────────────────────────────────
# GLOBAL STATE — loaded once at startup
# ─────────────────────────────────────────────

esm_model     = None
esm_tokenizer = None
ppi_model     = None

def load_models():
    global esm_model, esm_tokenizer, ppi_model

    # Load ESM-2
    logger.info("Loading ESM-2 tokenizer and model...")
    from transformers import EsmModel, EsmTokenizer
    esm_tokenizer = EsmTokenizer.from_pretrained(HF_MODEL_NAME)
    esm_model     = EsmModel.from_pretrained(HF_MODEL_NAME).eval().to(DEVICE)
    logger.info("ESM-2 loaded.")

    # Load trained PPI classifier
    if not Path(CHECKPOINT_PATH).exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {CHECKPOINT_PATH}. "
            "Run train.py first."
        )
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    cfg  = ckpt.get("cfg", {})
    ppi_model = PPIPredictor(
        input_dim   = cfg.get("input_dim",   1280),
        hidden_dims = cfg.get("hidden_dims", [512, 256, 128]),
        dropout     = cfg.get("dropout",     0.3),
    ).to(DEVICE)
    ppi_model.load_state_dict(ckpt["model_state_dict"])
    ppi_model.eval()
    logger.info(f"PPI classifier loaded (best epoch: {ckpt.get('epoch','?')}, "
                f"val MCC: {ckpt.get('val_mcc',0):.3f})")

# ─────────────────────────────────────────────
# CORE PREDICTION LOGIC
# ─────────────────────────────────────────────

def get_esm2_embedding(sequence: str) -> np.ndarray:
    """Returns [L, 1280] ESM-2 embedding for a protein sequence."""
    inputs = esm_tokenizer(
        sequence,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=MAX_SEQ_LEN + 2
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        out = esm_model(**inputs)
    # Strip BOS and EOS tokens
    emb = out.last_hidden_state[0, 1:-1, :].cpu().numpy()
    return emb[:min(len(sequence), MAX_SEQ_LEN)].astype(np.float32)

def run_ppi_prediction(embedding: np.ndarray, threshold: float) -> dict:
    """Runs the MLP classifier on ESM-2 embeddings."""
    t = torch.tensor(embedding, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        scores = ppi_model(t).squeeze(0).cpu().numpy()

    predicted = np.where(scores >= threshold)[0].tolist()
    return {
        "scores":          [round(float(s), 4) for s in scores],
        "predicted_sites": predicted,
        "n_interface":     len(predicted),
        "confidence":      round(float(scores[predicted].mean()) if predicted else 0.0, 4),
        "threshold":       threshold,
    }

# ─────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────

app = FastAPI(
    title       = "BioTargetAI",
    description = "PPI site prediction using ESM-2 + MLP classifier",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

@app.on_event("startup")
async def startup():
    load_models()

# ─────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────

VALID_AA = set("ACDEFGHIKLMNPQRSTVWYBZXUO")

class PredictRequest(BaseModel):
    sequence:  str
    threshold: Optional[float] = DECISION_THRESHOLD

    @validator("sequence")
    def validate_sequence(cls, v):
        v = v.strip().upper()
        if len(v) < 10:
            raise ValueError("Sequence too short (min 10 residues)")
        if len(v) > MAX_SEQ_LEN:
            raise ValueError(f"Sequence too long (max {MAX_SEQ_LEN} residues)")
        invalid = set(v) - VALID_AA
        if invalid:
            raise ValueError(f"Invalid amino acid characters: {invalid}")
        return v

class PredictResponse(BaseModel):
    sequence:          str
    length:            int
    scores:            list[float]
    predicted_sites:   list[int]
    n_interface:       int
    confidence:        float
    threshold:         float
    model_val_mcc:     float

# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "name":    "BioTargetAI",
        "version": "1.0.0",
        "status":  "ready",
        "model":   "ESM-2 650M + 3-layer MLP (focal loss)",
        "usage":   "POST /predict with {sequence: 'MKTAY...'}"
    }

@app.get("/health")
def health():
    return {
        "status":   "ok",
        "esm2":     esm_model is not None,
        "ppi_model": ppi_model is not None,
    }

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if esm_model is None or ppi_model is None:
        raise HTTPException(503, "Models not loaded yet — try again in a few seconds")

    try:
        # Step 1: ESM-2 embeddings
        embedding = get_esm2_embedding(req.sequence)

        # Step 2: PPI prediction
        result = run_ppi_prediction(embedding, req.threshold)

        # Load val MCC from checkpoint for display
        ckpt     = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        val_mcc  = float(ckpt.get("val_mcc", 0.0))

        return PredictResponse(
            sequence        = req.sequence,
            length          = len(req.sequence),
            model_val_mcc   = val_mcc,
            **result,
        )

    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(500, f"Prediction error: {str(e)}")