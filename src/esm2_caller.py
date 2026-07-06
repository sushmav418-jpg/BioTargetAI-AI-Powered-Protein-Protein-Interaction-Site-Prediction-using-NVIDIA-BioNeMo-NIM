"""
BioTargetAI — Phase 1b: ESM-2 Embedding Generator (local, HuggingFace)
========================================================================
Uses ESM-2 650M from HuggingFace transformers — faster download than
fair-esm's Meta CDN, same model weights, no API key needed.

Install:
  pip install transformers torch

Run:
  python src/esm2_caller.py --test     # test 1 sequence first
  python src/esm2_caller.py            # run all 362 sequences

Output:
  ./data/esm2_embeddings.pkl  —  { "PDBID_ChainA_ChainB": np.array [L, 1280] }
"""

import os
import pickle
import logging
import warnings
from pathlib import Path

import numpy as np
import torch
import h5py
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

HDF5_PATH      = "./data/ppi_dataset.h5"
EMBEDDINGS_OUT = "./data/esm2_embeddings.pkl"
HF_MODEL_NAME  = "facebook/esm2_t33_650M_UR50D"   # HuggingFace model ID
EMBEDDING_DIM  = 1280
MAX_SEQ_LEN    = 1022    # ESM-2 650M hard limit

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
# LOAD MODEL FROM HUGGINGFACE
# ─────────────────────────────────────────────

def load_model():
    """
    Downloads ESM-2 650M from HuggingFace (~2.5 GB, cached after first run).
    HuggingFace CDN is significantly faster than Meta's direct download.
    """
    try:
        from transformers import EsmModel, EsmTokenizer
    except ImportError:
        raise ImportError("Run: pip install transformers")

    logger.info("Loading ESM-2 650M from HuggingFace...")
    logger.info("First run downloads ~2.5 GB — this is a one-time download.")
    logger.info("Cached at: ~/.cache/huggingface/hub/")

    tokenizer = EsmTokenizer.from_pretrained(HF_MODEL_NAME)
    model     = EsmModel.from_pretrained(HF_MODEL_NAME)
    model     = model.eval().to(DEVICE)

    logger.info(f"Model ready on {DEVICE}")
    return model, tokenizer


# ─────────────────────────────────────────────
# LOAD SEQUENCES FROM HDF5
# ─────────────────────────────────────────────

def load_sequences(hdf5_path: str) -> dict:
    if not Path(hdf5_path).exists():
        raise FileNotFoundError(
            f"{hdf5_path} not found. Run dips_parser.py (Phase 1) first."
        )
    sequences = {}
    with h5py.File(hdf5_path, "r") as f:
        for key in f["sequences"].keys():
            seq = f["sequences"][key][()]
            sequences[key] = seq.decode("utf-8") if isinstance(seq, bytes) else seq

    logger.info(f"Loaded {len(sequences)} sequences from {hdf5_path}")
    return sequences


# ─────────────────────────────────────────────
# GET EMBEDDING FOR ONE SEQUENCE
# ─────────────────────────────────────────────

def get_embedding(model, tokenizer, sequence: str) -> np.ndarray:
    """
    Returns per-residue ESM-2 embeddings for one protein sequence.
    Shape: [L, 1280]

    HuggingFace ESM adds special tokens (BOS/EOS), which we strip.
    last_hidden_state shape: [1, L+2, 1280] → we slice [1:-1] to get [L, 1280]
    """
    inputs = tokenizer(
        sequence,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=MAX_SEQ_LEN + 2   # +2 for BOS and EOS
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    # last_hidden_state: [1, L+2, 1280]
    # Strip BOS (index 0) and EOS (index -1) to get [L, 1280]
    embedding = outputs.last_hidden_state[0, 1:-1, :].cpu().numpy()

    # Handle truncated sequences
    actual_len = min(len(sequence), MAX_SEQ_LEN)
    embedding  = embedding[:actual_len]

    return embedding.astype(np.float32)


# ─────────────────────────────────────────────
# BATCH PROCESS WITH RESUME SUPPORT
# ─────────────────────────────────────────────

def generate_embeddings(sequences: dict, output_path: str) -> dict:
    embeddings = {}

    # Resume: load existing if real (not mock)
    if Path(output_path).exists():
        with open(output_path, "rb") as f:
            existing = pickle.load(f)
        if existing:
            sample_std = np.array(next(iter(existing.values()))).std()
            if sample_std > 0.85:
                logger.warning(
                    f"Existing pkl has std={sample_std:.3f} — looks like mock data. "
                    "Regenerating from scratch."
                )
            else:
                embeddings = existing
                logger.info(
                    f"Resuming — {len(embeddings)} real embeddings already saved "
                    f"(sample std={sample_std:.3f})."
                )

    remaining = {k: v for k, v in sequences.items() if k not in embeddings}

    if not remaining:
        logger.info("All sequences already embedded.")
        return embeddings

    logger.info(f"Processing {len(remaining)} sequences...")
    model, tokenizer = load_model()
    failed = []

    for key, sequence in tqdm(remaining.items(), desc="ESM-2 embeddings"):
        if len(sequence) < 5:
            logger.warning(f"Skipping {key} — too short")
            continue

        if len(sequence) > MAX_SEQ_LEN:
            logger.warning(f"{key}: truncating {len(sequence)} → {MAX_SEQ_LEN}")
            sequence = sequence[:MAX_SEQ_LEN]

        try:
            emb = get_embedding(model, tokenizer, sequence)
            embeddings[key] = emb
        except Exception as e:
            logger.error(f"Failed {key}: {e}")
            failed.append(key)
            continue

        # Save every 10 to protect against crashes
        if len(embeddings) % 10 == 0:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "wb") as f:
                pickle.dump(embeddings, f)

    # Final save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(embeddings, f)

    logger.info(f"Saved {len(embeddings)} embeddings → {output_path}")
    if failed:
        logger.warning(f"{len(failed)} failed: {failed[:5]}")

    return embeddings


# ─────────────────────────────────────────────
# VALIDATE
# ─────────────────────────────────────────────

def validate(embeddings: dict, sequences: dict):
    print(f"\n{'═'*52}")
    print(f"  ESM-2 Embedding Generation — Summary")
    print(f"{'═'*52}")
    print(f"  Sequences requested : {len(sequences)}")
    print(f"  Embeddings saved    : {len(embeddings)}")
    print(f"  Success rate        : {100*len(embeddings)/max(len(sequences),1):.1f}%")

    if embeddings:
        k = next(iter(embeddings))
        v = np.array(embeddings[k])
        print(f"\n  Sample — {k}")
        print(f"    Shape : {v.shape}")
        print(f"    Mean  : {v.mean():.4f}   (real ESM-2: near 0, not exactly)")
        print(f"    Std   : {v.std():.4f}    (real ESM-2: 0.3–0.6, NOT ~1.0)")
        print(f"    NaN?  : {np.isnan(v).any()}")
        if v.std() > 0.85:
            print(f"\n  WARNING: std close to 1.0 — may still be mock data")
        else:
            print(f"\n  Embeddings look real and structured.")

    print(f"{'═'*52}\n")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    TEST_MODE = "--test" in sys.argv

    logger.info("BioTargetAI — ESM-2 local embedding generator")
    logger.info(f"Device : {DEVICE}")
    logger.info(f"Model  : {HF_MODEL_NAME} (HuggingFace)")

    sequences = load_sequences(HDF5_PATH)

    if TEST_MODE:
        logger.info("TEST MODE — 1 sequence only")
        model, tokenizer = load_model()
        k   = next(iter(sequences))
        seq = sequences[k]
        logger.info(f"  Key: {k}  Length: {len(seq)}")
        try:
            emb = get_embedding(model, tokenizer, seq)
            print(f"\n  SUCCESS")
            print(f"    Shape : {emb.shape}   (expected [{min(len(seq),MAX_SEQ_LEN)}, 1280])")
            print(f"    Mean  : {emb.mean():.4f}")
            print(f"    Std   : {emb.std():.4f}")
            if emb.std() < 0.85:
                print(f"\n  Real ESM-2 embeddings confirmed.")
                print(f"  Run without --test to process all {len(sequences)} sequences.")
            else:
                print(f"\n  Std is high — check model loaded correctly.")
        except Exception as e:
            print(f"\n  FAILED: {e}")
        sys.exit(0)

    # Full run
    embeddings = generate_embeddings(sequences, EMBEDDINGS_OUT)
    validate(embeddings, sequences)

    print("Done.")
    print(f"  File : {EMBEDDINGS_OUT}")
    print(f"  Next : python src/train.py")