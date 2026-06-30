"""
BioTargetAI — Phase 2: PPI Site Prediction Training
=====================================================
3-layer MLP on frozen ESM-2 residue embeddings (1280-dim per residue)
with Focal Loss to handle class imbalance (~15% interface residues).

Pipeline:
  ESM-2 embeddings [L × 1280]
        ↓
  3-layer MLP (residue-wise, shared weights)
        ↓
  P(interface) per residue  [L]
        ↓
  Focal Loss + BCE

Run:
  python train.py

Requirements:
  pip install torch numpy pandas h5py scikit-learn tqdm shap matplotlib
"""

import os
import pickle
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    roc_auc_score, f1_score, matthews_corrcoef,
    precision_score, recall_score, classification_report
)
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
import h5py

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# CONFIG  — change these to tune the run
# ─────────────────────────────────────────────

CFG = {
    # Paths
    "hdf5_path":        "./data/ppi_dataset.h5",
    "embeddings_path":  "./data/esm2_embeddings.pkl",
    "checkpoint_dir":   "./checkpoints",
    "plots_dir":        "./plots",

    # Model
    "input_dim":        1280,   # ESM-2 embedding size (fixed)
    "hidden_dims":      [512, 256, 128],  # 3 hidden layers
    "dropout":          0.3,

    # Training
    "epochs":           50,
    "batch_size":       1,      # 1 complex per batch (variable sequence lengths)
    "lr":               3e-4,
    "weight_decay":     1e-4,
    "grad_clip":        1.0,    # gradient clipping norm

    # Focal loss
    "focal_alpha":      0.85,   # weight for positive (interface) class
                                # bumped from 0.75 — your real data has 7.4% interface
                                # rate (more imbalanced than the 15% default assumed)
    "focal_gamma":      2.0,    # focusing parameter — 2.0 is the standard default

    # Threshold for converting probabilities to binary labels
    "decision_threshold": 0.4,  # lower than 0.5 because interface class is rare

    # Early stopping
    "patience":         8,      # stop if val loss doesn't improve for 8 epochs

    # Reproducibility
    "seed":             42,
}


# ─────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────

def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(CFG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {DEVICE}")


# ─────────────────────────────────────────────
# MOCK EMBEDDINGS (for testing without NIM)
# ─────────────────────────────────────────────

def create_mock_embeddings(hdf5_path: str, embeddings_path: str):
    """
    Generates fake ESM-2 embeddings so you can test the training loop
    before you have real BioNeMo NIM access.

    Each protein chain gets a random [L × 1280] float32 array.
    Replace with real NIM embeddings when ready.
    """
    if Path(embeddings_path).exists():
        return

    logger.info("Creating mock ESM-2 embeddings for testing...")
    mock = {}

    if Path(hdf5_path).exists():
        with h5py.File(hdf5_path, "r") as f:
            keys = list(f["labels"].keys())
        for key in keys:
            with h5py.File(hdf5_path, "r") as f:
                L = len(f["labels"][key][:])
            mock[key] = np.random.randn(L, 1280).astype(np.float32)
    else:
        # No HDF5 yet — create 200 synthetic complexes
        logger.info("No HDF5 found — creating 200 fully synthetic examples.")
        for i in range(200):
            L = np.random.randint(80, 400)
            key = f"MOCK{i:04d}_A_B"
            emb = np.random.randn(L, 1280).astype(np.float32)
            mock[key] = emb

    Path(embeddings_path).parent.mkdir(parents=True, exist_ok=True)
    with open(embeddings_path, "wb") as f:
        pickle.dump(mock, f)
    logger.info(f"Saved mock embeddings for {len(mock)} complexes → {embeddings_path}")


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class PPIDataset(Dataset):
    """
    Loads pre-computed ESM-2 embeddings and interface labels.

    Each item is one protein chain pair:
      embedding : FloatTensor [L, 1280]
      labels    : FloatTensor [L]   — 1.0 = interface, 0.0 = non-interface
      key       : str               — "PDBID_ChainA_ChainB"
    """

    def __init__(self, embeddings_path: str, hdf5_path: str, keys: list[str]):
        with open(embeddings_path, "rb") as f:
            self.embeddings = pickle.load(f)

        self.hdf5_path = hdf5_path
        self.keys = keys

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]
        emb = torch.tensor(self.embeddings[key], dtype=torch.float32)  # [L, 1280]

        if Path(self.hdf5_path).exists():
            with h5py.File(self.hdf5_path, "r") as f:
                labels = torch.tensor(
                    f["labels"][key][:], dtype=torch.float32
                )                                                       # [L]
        else:
            # Mock labels: ~15% interface, matching real PPI distribution
            L = emb.shape[0]
            labels = (torch.rand(L) < 0.15).float()

        return emb, labels, key


def build_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Splits data into train/val/test and returns DataLoaders."""

    with open(cfg["embeddings_path"], "rb") as f:
        embeddings = pickle.load(f)
    all_keys = list(embeddings.keys())

    train_keys, temp_keys = train_test_split(all_keys, test_size=0.2, random_state=cfg["seed"])
    val_keys,   test_keys = train_test_split(temp_keys, test_size=0.5, random_state=cfg["seed"])

    logger.info(f"Split — train: {len(train_keys)}, val: {len(val_keys)}, test: {len(test_keys)}")

    train_ds = PPIDataset(cfg["embeddings_path"], cfg["hdf5_path"], train_keys)
    val_ds   = PPIDataset(cfg["embeddings_path"], cfg["hdf5_path"], val_keys)
    test_ds  = PPIDataset(cfg["embeddings_path"], cfg["hdf5_path"], test_keys)

    # No custom collate needed — batch_size=1 avoids padding variable-length sequences
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=1, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────
# MODEL — 3-LAYER MLP
# ─────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """
    Single MLP block with LayerNorm, GELU, Dropout, and a residual skip.
    Using GELU instead of ReLU because ESM-2 itself uses GELU — keeps
    the activation space consistent.
    """
    def __init__(self, in_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm   = nn.LayerNorm(out_dim)
        self.act    = nn.GELU()
        self.drop   = nn.Dropout(dropout)
        # Projection for skip connection when dims change
        self.skip   = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.drop(self.linear(x)) + self.skip(x)))


class PPIPredictor(nn.Module):
    """
    Residue-level PPI interface predictor.

    Input  : [batch=1, L, 1280]  — per-residue ESM-2 embeddings
    Output : [batch=1, L]        — P(interface) per residue, in [0, 1]

    The MLP is applied residue-wise (shared weights across all positions),
    so the model generalises to any sequence length.
    """

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float):
        super().__init__()

        dims = [input_dim] + hidden_dims

        # Build 3 residual MLP blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(dims[i], dims[i + 1], dropout)
            for i in range(len(dims) - 1)
        ])

        # Final projection to scalar logit per residue
        self.head = nn.Linear(hidden_dims[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, L, 1280]
        for block in self.blocks:
            x = block(x)
        logits = self.head(x).squeeze(-1)   # [1, L]
        return torch.sigmoid(logits)        # [1, L] — probabilities


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# FOCAL LOSS
# ─────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification with severe class imbalance.

    Standard BCE gives equal weight to every residue — so a model that
    always predicts "non-interface" gets ~85% accuracy while learning nothing.

    Focal Loss down-weights easy negatives (confidently correct non-interface
    predictions) and focuses training on hard examples (ambiguous residues
    and the rare interface residues).

    Formula:
      FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Where:
      p_t   = model probability for the TRUE class
      alpha = weight for the positive (interface) class
      gamma = focusing exponent — 0 reduces to weighted BCE
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # preds, targets: both [N] (flattened across batch and sequence)
        preds   = preds.clamp(1e-7, 1 - 1e-7)   # numerical stability
        bce     = F.binary_cross_entropy(preds, targets, reduction="none")

        # p_t = probability assigned to the TRUE class
        p_t     = preds * targets + (1 - preds) * (1 - targets)

        # alpha_t: higher weight for positive (interface) class
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # Focal weight: (1 - p_t)^gamma
        focal_w = (1 - p_t) ** self.gamma

        loss = alpha_t * focal_w * bce
        return loss.mean()


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

def compute_metrics(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
    threshold: float
) -> dict:
    """
    Computes a full suite of metrics for imbalanced binary classification.
    MCC is the most informative single metric for imbalanced PPI prediction.
    """
    binary_preds = (all_preds >= threshold).astype(int)

    metrics = {
        "auc_roc":   roc_auc_score(all_labels, all_preds),
        "mcc":       matthews_corrcoef(all_labels, binary_preds),
        "f1":        f1_score(all_labels, binary_preds, zero_division=0),
        "precision": precision_score(all_labels, binary_preds, zero_division=0),
        "recall":    recall_score(all_labels, binary_preds, zero_division=0),
    }
    return metrics


# ─────────────────────────────────────────────
# TRAIN / EVAL LOOPS
# ─────────────────────────────────────────────

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    cfg: dict,
    is_train: bool
) -> tuple[float, dict]:
    """Single epoch of training or evaluation. Returns loss and metrics."""

    model.train() if is_train else model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for emb, labels, _ in loader:
            emb    = emb.to(DEVICE)      # [1, L, 1280]
            labels = labels.to(DEVICE)   # [1, L]

            preds = model(emb)           # [1, L]

            # Flatten for loss computation
            loss = criterion(preds.view(-1), labels.view(-1))

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                optimizer.step()

            total_loss += loss.item()
            all_preds.append(preds.detach().cpu().view(-1).numpy())
            all_labels.append(labels.cpu().view(-1).numpy())

    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    avg_loss   = total_loss / len(loader)
    metrics    = compute_metrics(all_preds, all_labels, cfg["decision_threshold"])

    return avg_loss, metrics


# ─────────────────────────────────────────────
# TRAINING ORCHESTRATION
# ─────────────────────────────────────────────

def train(cfg: dict):
    Path(cfg["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["plots_dir"]).mkdir(parents=True, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────────
    create_mock_embeddings(cfg["hdf5_path"], cfg["embeddings_path"])
    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = PPIPredictor(
        input_dim   = cfg["input_dim"],
        hidden_dims = cfg["hidden_dims"],
        dropout     = cfg["dropout"],
    ).to(DEVICE)

    logger.info(f"Model parameters: {count_parameters(model):,}")
    logger.info(f"Architecture:\n{model}")

    # ── Loss + Optimiser ──────────────────────────────────────────────────────
    criterion = FocalLoss(alpha=cfg["focal_alpha"], gamma=cfg["focal_gamma"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = cfg["lr"],
        weight_decay = cfg["weight_decay"]
    )
    # Cosine annealing: smoothly decays LR to 0 over all epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"]
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_mcc = -1.0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "train_mcc": [], "val_mcc": [], "val_auc": []}

    logger.info(f"\n{'═'*60}")
    logger.info(f"  Starting training for {cfg['epochs']} epochs")
    logger.info(f"  Focal Loss α={cfg['focal_alpha']}, γ={cfg['focal_gamma']}")
    logger.info(f"  Decision threshold: {cfg['decision_threshold']}")
    logger.info(f"{'═'*60}\n")

    for epoch in range(1, cfg["epochs"] + 1):
        train_loss, train_m = run_epoch(
            model, train_loader, criterion, optimizer, cfg, is_train=True
        )
        val_loss, val_m = run_epoch(
            model, val_loader, criterion, None, cfg, is_train=False
        )
        scheduler.step()

        # Track history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_mcc"].append(train_m["mcc"])
        history["val_mcc"].append(val_m["mcc"])
        history["val_auc"].append(val_m["auc_roc"])

        # ── Logging ───────────────────────────────────────────────────────────
        logger.info(
            f"Epoch {epoch:03d}/{cfg['epochs']} | "
            f"Train Loss: {train_loss:.4f}  MCC: {train_m['mcc']:.3f} | "
            f"Val Loss: {val_loss:.4f}  MCC: {val_m['mcc']:.3f}  "
            f"AUC: {val_m['auc_roc']:.3f}  F1: {val_m['f1']:.3f}"
        )

        # ── Checkpoint (best MCC on val) ──────────────────────────────────────
        if val_m["mcc"] > best_val_mcc:
            best_val_mcc = val_m["mcc"]
            patience_counter = 0
            ckpt_path = os.path.join(cfg["checkpoint_dir"], "best_model.pt")
            torch.save({
                "epoch":      epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mcc":    val_m["mcc"],
                "val_auc":    val_m["auc_roc"],
                "cfg":        cfg,
            }, ckpt_path)
            logger.info(f"  ✓ New best MCC: {best_val_mcc:.4f} — checkpoint saved.")
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                logger.info(f"\n  Early stopping at epoch {epoch} (patience={cfg['patience']})")
                break

    # ── Test evaluation ───────────────────────────────────────────────────────
    logger.info("\nLoading best checkpoint for test evaluation...")
    ckpt = torch.load(os.path.join(cfg["checkpoint_dir"], "best_model.pt"), map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])

    _, test_m = run_epoch(model, test_loader, criterion, None, cfg, is_train=False)

    print(f"\n{'═'*50}")
    print(f"  TEST RESULTS (best checkpoint @ epoch {ckpt['epoch']})")
    print(f"{'═'*50}")
    print(f"  AUC-ROC   : {test_m['auc_roc']:.4f}")
    print(f"  MCC       : {test_m['mcc']:.4f}")
    print(f"  F1        : {test_m['f1']:.4f}")
    print(f"  Precision : {test_m['precision']:.4f}")
    print(f"  Recall    : {test_m['recall']:.4f}")
    print(f"{'═'*50}\n")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_training_curves(history, cfg["plots_dir"])
    logger.info(f"Training curves saved to {cfg['plots_dir']}/")

    return model, history


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────

def plot_training_curves(history: dict, plots_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("BioTargetAI — PPI Predictor Training", fontsize=13, fontweight="bold")

    axes[0].plot(history["train_loss"], label="Train", linewidth=2)
    axes[0].plot(history["val_loss"],   label="Val",   linewidth=2)
    axes[0].set_title("Focal Loss"); axes[0].set_xlabel("Epoch")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history["train_mcc"], label="Train MCC", linewidth=2)
    axes[1].plot(history["val_mcc"],   label="Val MCC",   linewidth=2)
    axes[1].set_title("Matthews Correlation Coefficient")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylim(-0.1, 1.0)
    axes[1].legend(); axes[1].grid(alpha=0.3)

    axes[2].plot(history["val_auc"], color="green", linewidth=2)
    axes[2].set_title("Validation AUC-ROC")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylim(0.4, 1.0)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────
# INFERENCE FUNCTION (used by FastAPI later)
# ─────────────────────────────────────────────

def predict_interface(
    model: nn.Module,
    embedding: np.ndarray,
    threshold: float = 0.4
) -> dict:
    """
    Run inference on a single protein chain.

    Args:
        model     : trained PPIPredictor
        embedding : np.array [L, 1280] from BioNeMo ESM-2 NIM
        threshold : decision boundary for binary label

    Returns dict with:
        scores        : float list [L]  — P(interface) per residue
        predicted_sites : int list     — 0-based indices of predicted interface residues
        confidence    : float          — mean score at predicted sites
    """
    model.eval()
    with torch.no_grad():
        emb    = torch.tensor(embedding, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        scores = model(emb).squeeze(0).cpu().numpy()   # [L]

    predicted_sites = np.where(scores >= threshold)[0].tolist()
    confidence = float(scores[predicted_sites].mean()) if predicted_sites else 0.0

    return {
        "scores":           scores.tolist(),
        "predicted_sites":  predicted_sites,
        "n_interface":      len(predicted_sites),
        "confidence":       round(confidence, 4),
    }


# ─────────────────────────────────────────────
# SHAP EXPLAINABILITY  (run after training)
# ─────────────────────────────────────────────

def run_shap_analysis(
    model: nn.Module,
    embeddings_path: str,
    n_samples: int = 5,
    plots_dir: str = "./plots"
):
    """
    Computes SHAP values for the first `n_samples` proteins.

    Shows which of the 1280 ESM-2 embedding dimensions most influence
    the interface prediction — this is the explainability feature that
    makes BioTargetAI research-grade.

    Slow on CPU — run after training on a small subset.
    """
    try:
        import shap
    except ImportError:
        logger.warning("SHAP not installed. Run: pip install shap")
        return

    logger.info(f"Running SHAP analysis on {n_samples} proteins...")

    with open(embeddings_path, "rb") as f:
        embeddings = pickle.load(f)

    keys = list(embeddings.keys())[:n_samples]

    # Flatten all residues from selected proteins into one matrix
    X = np.vstack([embeddings[k] for k in keys])   # [total_residues, 1280]

    # SHAP wrapper: model expects [N, 1280] and returns [N] probabilities
    def model_fn(x):
        t = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            # Reshape: treat each residue independently
            t2 = torch.tensor(x, dtype=torch.float32).to(DEVICE)
            t2 = t2.unsqueeze(0)
            out = model(t2).squeeze(0)
        return out.cpu().numpy()

    # Use KernelExplainer (model-agnostic) — slower but works on any model
    # For speed, use only 50 background samples
    background = X[np.random.choice(len(X), min(50, len(X)), replace=False)]
    explainer  = shap.KernelExplainer(
        lambda x: np.array([
            model(torch.tensor(xi, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE))
                 .squeeze().cpu().item()
            for xi in x
        ]),
        background[:10]   # very small background for speed
    )

    shap_sample = X[:20]  # only 20 residues for quick demo
    shap_values = explainer.shap_values(shap_sample, nsamples=50)

    # Bar plot: top 20 most important embedding dimensions
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_dims = np.argsort(mean_abs_shap)[::-1][:20]

    plt.figure(figsize=(10, 5))
    plt.bar(range(20), mean_abs_shap[top_dims], color="#7F77DD")
    plt.xticks(range(20), [f"dim_{d}" for d in top_dims], rotation=45, ha="right", fontsize=8)
    plt.title("Top 20 ESM-2 Embedding Dimensions by SHAP Importance\n(BioTargetAI PPI Predictor)")
    plt.xlabel("Embedding Dimension"); plt.ylabel("Mean |SHAP value|")
    plt.tight_layout()
    shap_path = os.path.join(plots_dir, "shap_importance.png")
    plt.savefig(shap_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"SHAP plot saved to {shap_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

from typing import Optional

if __name__ == "__main__":

    # ── Train ─────────────────────────────────────────────────────────────────
    model, history = train(CFG)

    # ── Quick inference demo ──────────────────────────────────────────────────
    logger.info("\nRunning inference demo on a synthetic protein...")
    fake_embedding = np.random.randn(150, 1280).astype(np.float32)
    result = predict_interface(model, fake_embedding, threshold=CFG["decision_threshold"])

    print(f"\n{'─'*40}")
    print(f"  Inference Demo (L=150 residues)")
    print(f"{'─'*40}")
    print(f"  Predicted interface residues : {result['n_interface']}")
    print(f"  Residue indices              : {result['predicted_sites'][:10]}{'...' if len(result['predicted_sites']) > 10 else ''}")
    print(f"  Mean confidence at sites     : {result['confidence']:.4f}")
    print(f"{'─'*40}\n")

    # ── SHAP (optional — slow on CPU, skip if needed) ─────────────────────────
    # Uncomment to run:
    # run_shap_analysis(model, CFG["embeddings_path"], n_samples=3, plots_dir=CFG["plots_dir"])

    print("✓ Training complete.")
    print(f"  Best model   : {CFG['checkpoint_dir']}/best_model.pt")
    print(f"  Training plot: {CFG['plots_dir']}/training_curves.png")
    print(f"\n  Next step: swap mock embeddings for real BioNeMo ESM-2 NIM output,")
    print(f"  then hook predict_interface() into your FastAPI /predict endpoint.")