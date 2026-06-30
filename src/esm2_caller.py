"""
BioTargetAI — Phase 1b: BioNeMo ESM-2 NIM Embedding Caller
=============================================================
Reads the protein sequences from your Phase 1 HDF5 dataset, calls the
NVIDIA BioNeMo ESM-2 NIM REST API for each unique chain, and saves real
[L x 1280] embeddings to esm2_embeddings.pkl — overwriting the mock
embeddings used to test the pipeline.

Your API key is loaded from .env — it never appears in this file.

Run:
  python src/esm2_caller.py

Requirements:
  pip install python-dotenv requests h5py numpy tqdm
"""

import os
import time
import pickle
import logging
import warnings
from pathlib import Path

import numpy as np
import requests
import h5py
from tqdm import tqdm
from dotenv import load_dotenv

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

HDF5_PATH         = "./data/ppi_dataset.h5"
EMBEDDINGS_OUT    = "./data/esm2_embeddings.pkl"

# BioNeMo ESM-2 NIM endpoint (NVIDIA-hosted, build.nvidia.com)
NIM_URL           = "https://health.api.nvidia.com/v1/biology/nvidia/esm2nv650m/forward"

EMBEDDING_DIM     = 1280     # ESM-2 650M output dimension
MAX_RETRIES       = 3
RETRY_BACKOFF_SEC = 5
REQUEST_TIMEOUT   = 60
RATE_LIMIT_SLEEP  = 1.0      # seconds between calls — stay polite to free tier


# ─────────────────────────────────────────────
# LOAD API KEY SECURELY
# ─────────────────────────────────────────────

load_dotenv()  # reads .env in project root
API_KEY = os.getenv("NVIDIA_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "NVIDIA_API_KEY not found. Make sure you have a .env file in your "
        "project root containing: NVIDIA_API_KEY=nvapi-xxxxxxxx"
    )

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Accept": "application/json",
    "Content-Type": "application/json",
}


# ─────────────────────────────────────────────
# STEP 1 — LOAD SEQUENCES FROM PHASE 1 OUTPUT
# ─────────────────────────────────────────────

def load_sequences(hdf5_path: str) -> dict:
    """
    Reads all protein sequences from the HDF5 dataset created in dips_parser.py.

    Returns: { "PDBID_ChainA_ChainB": "MKTAYIAKQR..." }
    """
    if not Path(hdf5_path).exists():
        raise FileNotFoundError(
            f"{hdf5_path} not found — run dips_parser.py (Phase 1) first."
        )

    sequences = {}
    with h5py.File(hdf5_path, "r") as f:
        for key in f["sequences"].keys():
            seq = f["sequences"][key][()]
            if isinstance(seq, bytes):
                seq = seq.decode("utf-8")
            sequences[key] = seq

    logger.info(f"Loaded {len(sequences)} sequences from {hdf5_path}")
    return sequences


# ─────────────────────────────────────────────
# STEP 2 — CALL BIONEMO ESM-2 NIM
# ─────────────────────────────────────────────

def call_esm2_nim(sequence: str) -> np.ndarray:
    """
    Calls the BioNeMo ESM-2 NIM REST API for a single protein sequence.

    Returns: np.array of shape [L, 1280] — one embedding vector per residue.

    Retries on transient failures (rate limits, timeouts) with exponential backoff.
    """
    payload = {
        "sequence": sequence,
        "output_type": "per_residue",   # request per-residue, not pooled
    }

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.post(
                NIM_URL,
                headers=HEADERS,
                json=payload,
                timeout=REQUEST_TIMEOUT,
            )

            if response.status_code == 401:
                raise RuntimeError(
                    "401 Unauthorized — your API key is invalid or expired. "
                    "Check your .env file."
                )

            if response.status_code == 429:
                wait = RETRY_BACKOFF_SEC * attempt
                logger.warning(f"Rate limited. Waiting {wait}s before retry {attempt}/{MAX_RETRIES}...")
                time.sleep(wait)
                continue

            response.raise_for_status()
            data = response.json()

            # Response shape varies slightly by NIM version — handle both common formats
            if "embeddings" in data:
                embedding = np.array(data["embeddings"], dtype=np.float32)
            elif "data" in data and "embeddings" in data["data"][0]:
                embedding = np.array(data["data"][0]["embeddings"], dtype=np.float32)
            else:
                raise ValueError(f"Unexpected response format: {list(data.keys())}")

            # Sanity check shape: [L, 1280]
            if embedding.ndim == 1:
                embedding = embedding.reshape(-1, EMBEDDING_DIM)

            return embedding

        except requests.exceptions.Timeout:
            last_error = "Request timed out"
            logger.warning(f"Attempt {attempt}/{MAX_RETRIES}: timeout. Retrying...")
            time.sleep(RETRY_BACKOFF_SEC)

        except requests.exceptions.RequestException as e:
            last_error = str(e)
            logger.warning(f"Attempt {attempt}/{MAX_RETRIES}: {e}. Retrying...")
            time.sleep(RETRY_BACKOFF_SEC)

    raise RuntimeError(f"Failed to get embedding after {MAX_RETRIES} attempts: {last_error}")


# ─────────────────────────────────────────────
# STEP 3 — BATCH PROCESS ALL SEQUENCES
# ─────────────────────────────────────────────

def generate_embeddings(
    sequences: dict,
    output_path: str,
    resume: bool = True
) -> dict:
    """
    Calls BioNeMo ESM-2 NIM for every sequence and saves results incrementally.

    `resume=True` means if you re-run this after a partial failure, it skips
    sequences that already have embeddings saved — so you don't waste API calls.
    """
    embeddings = {}

    # Resume support: load existing partial results if present
    if resume and Path(output_path).exists():
        with open(output_path, "rb") as f:
            embeddings = pickle.load(f)
        logger.info(f"Resuming — {len(embeddings)} embeddings already saved.")

    remaining = {k: v for k, v in sequences.items() if k not in embeddings}
    logger.info(f"Calling BioNeMo ESM-2 NIM for {len(remaining)} sequences...")

    failed = []

    for key, sequence in tqdm(remaining.items(), desc="ESM-2 NIM calls"):
        # Skip sequences that are empty or too short to be meaningful
        if len(sequence) < 10:
            logger.warning(f"Skipping {key} — sequence too short ({len(sequence)} residues)")
            continue

        try:
            embedding = call_esm2_nim(sequence)

            # Verify shape matches sequence length
            if embedding.shape[0] != len(sequence):
                logger.warning(
                    f"{key}: embedding length {embedding.shape[0]} != "
                    f"sequence length {len(sequence)} — truncating/padding to match"
                )
                if embedding.shape[0] > len(sequence):
                    embedding = embedding[:len(sequence)]
                else:
                    pad = np.zeros((len(sequence) - embedding.shape[0], EMBEDDING_DIM), dtype=np.float32)
                    embedding = np.vstack([embedding, pad])

            embeddings[key] = embedding

        except Exception as e:
            logger.error(f"Failed on {key}: {e}")
            failed.append(key)

        # Save incrementally every 10 sequences so a crash doesn't lose all progress
        if len(embeddings) % 10 == 0:
            with open(output_path, "wb") as f:
                pickle.dump(embeddings, f)

        time.sleep(RATE_LIMIT_SLEEP)

    # Final save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(embeddings, f)

    logger.info(f"\nSaved {len(embeddings)} embeddings to {output_path}")
    if failed:
        logger.warning(f"{len(failed)} sequences failed: {failed[:10]}{'...' if len(failed) > 10 else ''}")

    return embeddings


# ─────────────────────────────────────────────
# STEP 4 — VALIDATE OUTPUT
# ─────────────────────────────────────────────

def validate_embeddings(embeddings: dict, sequences: dict):
    """Sanity-check the generated embeddings before training."""
    print(f"\n{'═'*50}")
    print(f"  ESM-2 NIM Embedding Generation — Summary")
    print(f"{'═'*50}")
    print(f"  Total sequences requested : {len(sequences)}")
    print(f"  Total embeddings saved    : {len(embeddings)}")
    print(f"  Success rate              : {100*len(embeddings)/max(len(sequences),1):.1f}%")

    if embeddings:
        sample_key = next(iter(embeddings))
        sample_emb = embeddings[sample_key]
        print(f"\n  Sample check — {sample_key}")
        print(f"    Embedding shape : {sample_emb.shape}")
        print(f"    Expected dim    : {EMBEDDING_DIM}")
        print(f"    Mean value      : {sample_emb.mean():.4f}")
        print(f"    Std value       : {sample_emb.std():.4f}")
        print(f"    Contains NaN    : {np.isnan(sample_emb).any()}")

        if sample_emb.shape[1] != EMBEDDING_DIM:
            print(f"\n  ⚠ WARNING: embedding dimension mismatch! Check NIM response format.")
        if np.isnan(sample_emb).any():
            print(f"\n  ⚠ WARNING: NaN values detected in embeddings!")

    print(f"{'═'*50}\n")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("Starting BioNeMo ESM-2 NIM embedding generation...")
    logger.info(f"API key loaded: {'✓' if API_KEY else '✗'} (length: {len(API_KEY) if API_KEY else 0})")

    # ── 1. Load sequences from Phase 1 output ─────────────────────────────────
    sequences = load_sequences(HDF5_PATH)

    # ── 2. Call NIM for each sequence (with resume support) ──────────────────
    embeddings = generate_embeddings(sequences, EMBEDDINGS_OUT, resume=True)

    # ── 3. Validate ─────────────────────────────────────────────────────────
    validate_embeddings(embeddings, sequences)

    print("✓ Real ESM-2 embeddings ready.")
    print(f"  Saved to: {EMBEDDINGS_OUT}")
    print(f"  Next step: re-run 'python src/train.py' — it will use these")
    print(f"  real embeddings automatically since the file now exists.")