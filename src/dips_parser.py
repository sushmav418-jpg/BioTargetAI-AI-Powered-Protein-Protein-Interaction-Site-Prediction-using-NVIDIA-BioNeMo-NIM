"""
BioTargetAI — DIPS Dataset Parser
===================================
Parses PDB files from the DIPS (Database of Interacting Protein Structures)
dataset using BioPython, extracts per-residue features, and labels interface
residues (residues within a distance threshold of the partner chain).

Output: HDF5 file with columns:
  [pdb_id, chain_id, residue_index, resname, sequence, embedding_placeholder, is_interface]

Install dependencies:
  pip install biopython numpy pandas h5py tqdm requests
"""

import os
import warnings
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import h5py
from tqdm import tqdm
from Bio import PDB
from Bio.PDB import PDBParser, NeighborSearch, Selection
from Bio.PDB.Polypeptide import PPBuilder, is_aa
from Bio.SeqUtils import seq1

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

INTERFACE_DISTANCE_THRESHOLD = 8.0   # Angstroms — standard in PPI literature
MIN_RESIDUES_PER_CHAIN = 30          # Skip very short chains / peptide fragments
MAX_CHAIN_LENGTH = 1200              # Skip very long proteins (memory / NIM limits)
CONTACT_ATOM = "CA"                  # Use Cα atoms for distance calculation
                                     # Swap to None to use all heavy atoms (slower, more accurate)


# ─────────────────────────────────────────────
# STEP 1 — DOWNLOAD / LOCATE DIPS DATA
# ─────────────────────────────────────────────

def download_dips_sample(output_dir: str = "./data/pdb_files", n_samples: int = 50):
    """
    Downloads a small sample of PDB files from RCSB for quick testing.

    For the full DIPS dataset, download from:
      https://zenodo.org/record/4815267  (DIPS-Plus, ~6 GB compressed)

    Then extract and point `pdb_dir` at the folder containing .pdb files.
    """
    import urllib.request

    # A hand-picked list of well-studied heterodimers from PDB (good for testing)
    sample_pdb_ids = [
        "1A2K", "1AY7", "1B6C", "1BUH", "1CLV",
        "1D6R", "1DFJ", "1E6E", "1EAW", "1EWY",
        "1F34", "1FCC", "1FFW", "1FLE", "1FSK",
        "1GCQ", "1GHQ", "1GPW", "1H9D", "1HE1",
        "1IB1", "1IQD", "1J2J", "1JK9", "1JMO",
        "1K74", "1KAC", "1KKL", "1KLU", "1KTZ",
        "1LFD", "1M10", "1MAH", "1MQ8", "1N2C",
        "1NCA", "1NW9", "1OFU", "1OYV", "1P2J",
        "1QA9", "1R8S", "1RLB", "1RV6", "1S1Q",
        "1SBB", "1T6B", "1TMQ", "1UDI", "1VFB",
    ][:n_samples]

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    base_url = "https://files.rcsb.org/download/{}.pdb"

    downloaded = []
    logger.info(f"Downloading {n_samples} sample PDB files to {output_dir}/")

    for pdb_id in tqdm(sample_pdb_ids, desc="Downloading PDBs"):
        out_path = os.path.join(output_dir, f"{pdb_id}.pdb")
        if os.path.exists(out_path):
            downloaded.append(out_path)
            continue
        try:
            urllib.request.urlretrieve(base_url.format(pdb_id), out_path)
            downloaded.append(out_path)
        except Exception as e:
            logger.warning(f"Failed to download {pdb_id}: {e}")

    logger.info(f"Downloaded {len(downloaded)} PDB files.")
    return downloaded


# ─────────────────────────────────────────────
# STEP 2 — PARSE A SINGLE PDB FILE
# ─────────────────────────────────────────────

def get_ca_atoms(chain) -> list:
    """Return all Cα atoms from standard amino acid residues in a chain."""
    ca_atoms = []
    for residue in chain:
        if not is_aa(residue, standard=True):
            continue
        if "CA" in residue:
            ca_atoms.append(residue["CA"])
    return ca_atoms


def get_chain_sequence(chain) -> str:
    """Extract one-letter amino acid sequence from a chain."""
    ppb = PPBuilder()
    seq = ""
    for pp in ppb.build_peptides(chain):
        seq += str(pp.get_sequence())
    return seq


def label_interface_residues(
    chain_a,
    chain_b,
    threshold: float = INTERFACE_DISTANCE_THRESHOLD,
    use_ca_only: bool = True
) -> tuple[set, set]:
    """
    Identifies interface residues between two protein chains.

    A residue in chain A is labelled as interface if ANY of its atoms
    (or just its Cα) is within `threshold` Angstroms of ANY atom in chain B.

    Returns:
        interface_a: set of residue IDs in chain A at the interface
        interface_b: set of residue IDs in chain B at the interface
    """
    if use_ca_only:
        atoms_a = get_ca_atoms(chain_a)
        atoms_b = get_ca_atoms(chain_b)
    else:
        # Use all heavy atoms — more accurate, but ~10x slower
        atoms_a = [atom for res in chain_a if is_aa(res, standard=True)
                   for atom in res.get_atoms() if atom.element != "H"]
        atoms_b = [atom for res in chain_b if is_aa(res, standard=True)
                   for atom in res.get_atoms() if atom.element != "H"]

    if not atoms_a or not atoms_b:
        return set(), set()

    # NeighborSearch builds a KD-tree — O(log n) lookups, fast on large proteins
    ns_b = NeighborSearch(atoms_b)
    ns_a = NeighborSearch(atoms_a)

    interface_a = set()
    interface_b = set()

    for atom in atoms_a:
        neighbors = ns_b.search(atom.coord, threshold, level="R")  # level R = residue
        if neighbors:
            interface_a.add(atom.get_parent().get_id())

    for atom in atoms_b:
        neighbors = ns_a.search(atom.coord, threshold, level="R")
        if neighbors:
            interface_b.add(atom.get_parent().get_id())

    return interface_a, interface_b


def parse_pdb_file(pdb_path: str) -> list[dict]:
    """
    Parses a single PDB file and returns a list of residue-level records.

    Each record contains:
      - pdb_id        : 4-letter PDB code
      - chain_id      : which chain (A, B, etc.)
      - residue_id    : BioPython residue ID tuple (hetflag, seqnum, icode)
      - residue_index : sequential 0-based index within the chain
      - resname       : 3-letter residue name (GLY, ALA, ...)
      - aa            : 1-letter amino acid code
      - is_interface  : 1 if within threshold of partner chain, else 0
    """
    parser = PDBParser(QUIET=True)
    pdb_id = Path(pdb_path).stem.upper()

    try:
        structure = parser.get_structure(pdb_id, pdb_path)
    except Exception as e:
        logger.warning(f"Could not parse {pdb_path}: {e}")
        return []

    model = structure[0]  # Use first model (handles NMR ensembles)

    # Collect standard protein chains only
    protein_chains = []
    for chain in model:
        residues = [r for r in chain if is_aa(r, standard=True)]
        if MIN_RESIDUES_PER_CHAIN <= len(residues) <= MAX_CHAIN_LENGTH:
            protein_chains.append(chain)

    if len(protein_chains) < 2:
        # Need at least 2 chains for a PPI
        return []

    records = []

    # Process all unique pairs of chains
    processed_pairs = set()
    for i, chain_a in enumerate(protein_chains):
        for j, chain_b in enumerate(protein_chains):
            if i >= j:
                continue
            pair_key = (chain_a.id, chain_b.id)
            if pair_key in processed_pairs:
                continue
            processed_pairs.add(pair_key)

            interface_a, interface_b = label_interface_residues(chain_a, chain_b)

            # Skip pairs with no detected interface (non-interacting chains)
            if not interface_a and not interface_b:
                continue

            for chain, interface_residues in [(chain_a, interface_a), (chain_b, interface_b)]:
                aa_residues = [r for r in chain if is_aa(r, standard=True)]
                for idx, residue in enumerate(aa_residues):
                    try:
                        aa_letter = seq1(residue.get_resname())
                    except Exception:
                        aa_letter = "X"

                    records.append({
                        "pdb_id": pdb_id,
                        "chain_id": chain.id,
                        "partner_chain_id": chain_b.id if chain == chain_a else chain_a.id,
                        "residue_id": str(residue.get_id()),
                        "residue_index": idx,
                        "resname": residue.get_resname(),
                        "aa": aa_letter,
                        "is_interface": 1 if residue.get_id() in interface_residues else 0,
                    })

    return records


# ─────────────────────────────────────────────
# STEP 3 — BATCH PROCESS ALL PDB FILES
# ─────────────────────────────────────────────

def build_dataset(pdb_dir: str, output_csv: str = "./data/ppi_labels.csv") -> pd.DataFrame:
    """
    Processes all .pdb files in a directory and saves labelled residue data to CSV.
    """
    pdb_files = list(Path(pdb_dir).glob("*.pdb"))
    logger.info(f"Found {len(pdb_files)} PDB files in {pdb_dir}")

    all_records = []
    skipped = 0

    for pdb_path in tqdm(pdb_files, desc="Parsing PDB files"):
        records = parse_pdb_file(str(pdb_path))
        if records:
            all_records.extend(records)
        else:
            skipped += 1

    logger.info(f"Parsed {len(pdb_files) - skipped} files, skipped {skipped}")
    logger.info(f"Total residue records: {len(all_records)}")

    df = pd.DataFrame(all_records)

    if df.empty:
        logger.error("No records found — check your PDB directory.")
        return df

    # ── Class balance report ──────────────────────────────────────────────────
    total = len(df)
    n_interface = df["is_interface"].sum()
    n_non_interface = total - n_interface
    logger.info(
        f"Interface residues: {n_interface} ({100*n_interface/total:.1f}%) | "
        f"Non-interface: {n_non_interface} ({100*n_non_interface/total:.1f}%)"
    )
    # Expect ~10-20% interface — if much lower, check threshold or chain filtering

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    logger.info(f"Saved dataset to {output_csv}")

    return df


# ─────────────────────────────────────────────
# STEP 4 — SAVE TO HDF5 (EFFICIENT FOR TRAINING)
# ─────────────────────────────────────────────

def save_to_hdf5(df: pd.DataFrame, output_hdf5: str = "./data/ppi_dataset.h5"):
    """
    Saves the labelled dataset to HDF5 format for fast loading during training.

    Structure:
      /sequences/pdb_id_chainA_chainB  -> amino acid sequence string
      /labels/pdb_id_chainA_chainB     -> numpy array of is_interface per residue
      /metadata                        -> DataFrame with all residue-level info
    """
    Path(output_hdf5).parent.mkdir(parents=True, exist_ok=True)

    # h5py cannot store numpy's generic object dtype (dtype('O')) directly —
    # string columns need explicit variable-length string encoding.
    str_dtype = h5py.string_dtype(encoding="utf-8")

    with h5py.File(output_hdf5, "w") as f:
        # Save full metadata table
        meta_group = f.create_group("metadata")
        for col in df.columns:
            values = df[col].astype(str).values
            meta_group.create_dataset(col, data=values, dtype=str_dtype)

        # Save per-complex sequences and labels
        seq_group = f.create_group("sequences")
        label_group = f.create_group("labels")

        groups = df.groupby(["pdb_id", "chain_id", "partner_chain_id"])
        for (pdb_id, chain_id, partner_id), group in groups:
            key = f"{pdb_id}_{chain_id}_{partner_id}"
            sequence = "".join(group.sort_values("residue_index")["aa"].tolist())
            labels = group.sort_values("residue_index")["is_interface"].values.astype(np.int8)

            # Sequence is a single string -> store with explicit string dtype
            seq_group.create_dataset(key, data=sequence, dtype=str_dtype)
            # Labels are numeric -> no dtype issue, store as-is
            label_group.create_dataset(key, data=labels)

    logger.info(f"Saved HDF5 dataset to {output_hdf5}")
    logger.info(f"  Groups (chain pairs): {len(df.groupby(['pdb_id','chain_id','partner_chain_id']))}")


# ─────────────────────────────────────────────
# STEP 5 — PYTORCH DATASET CLASS
# ─────────────────────────────────────────────

def build_pytorch_dataset_class():
    """
    Returns the PyTorch Dataset class as a string.
    Save this to dataset.py in your project.
    You will call this after getting ESM-2 embeddings from BioNeMo NIM.
    """
    code = '''
import torch
from torch.utils.data import Dataset
import h5py
import numpy as np


class PPIDataset(Dataset):
    """
    PyTorch Dataset for PPI interface residue prediction.

    Expects embeddings pre-computed from BioNeMo ESM-2 NIM and saved as
    a dict: { "pdb_id_chainA_chainB": np.array of shape [L, 1280] }

    Usage:
        dataset = PPIDataset("data/ppi_dataset.h5", "data/esm2_embeddings.pkl")
        loader  = DataLoader(dataset, batch_size=1, shuffle=True)
        # batch_size=1 because sequences have variable length
    """

    def __init__(self, hdf5_path: str, embeddings_path: str):
        import pickle
        self.hdf5_path = hdf5_path
        with open(embeddings_path, "rb") as f:
            self.embeddings = pickle.load(f)  # dict: key -> np.array [L, 1280]

        with h5py.File(hdf5_path, "r") as f:
            self.keys = list(f["labels"].keys())
            # Filter to keys we have embeddings for
            self.keys = [k for k in self.keys if k in self.embeddings]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]
        with h5py.File(self.hdf5_path, "r") as f:
            labels = torch.tensor(f["labels"][key][:], dtype=torch.float32)

        embedding = torch.tensor(self.embeddings[key], dtype=torch.float32)
        # embedding: [L, 1280]
        # labels:    [L]  — 1.0 at interface residues, 0.0 elsewhere
        return embedding, labels, key
'''
    return code


# ─────────────────────────────────────────────
# STEP 6 — QUICK DATASET STATS
# ─────────────────────────────────────────────

def print_dataset_stats(df: pd.DataFrame):
    """Print a summary of the parsed dataset."""
    print("\n" + "═" * 50)
    print("  BioTargetAI — Dataset Statistics")
    print("═" * 50)
    print(f"  Total PDB complexes : {df['pdb_id'].nunique()}")
    print(f"  Total chain pairs   : {df.groupby(['pdb_id','chain_id','partner_chain_id']).ngroups}")
    print(f"  Total residues      : {len(df):,}")
    print(f"  Interface residues  : {df['is_interface'].sum():,} "
          f"({100*df['is_interface'].mean():.1f}%)")
    print(f"  Non-interface       : {(~df['is_interface'].astype(bool)).sum():,} "
          f"({100*(1-df['is_interface'].mean()):.1f}%)")
    print(f"  Avg chain length    : {df.groupby(['pdb_id','chain_id'])['residue_index'].max().mean():.0f} residues")
    print("═" * 50 + "\n")


# ─────────────────────────────────────────────
# MAIN — RUN THE FULL PIPELINE
# ─────────────────────────────────────────────

if __name__ == "__main__":
    PDB_DIR    = "./data/pdb_files"
    OUTPUT_CSV = "./data/ppi_labels.csv"
    OUTPUT_H5  = "./data/ppi_dataset.h5"

    # ── 1. Download sample PDB files (skip if you have full DIPS) ────────────
    logger.info("Step 1: Downloading sample PDB files...")
    download_dips_sample(output_dir=PDB_DIR, n_samples=50)

    # ── 2. Parse all PDB files and label interface residues ───────────────────
    logger.info("Step 2: Parsing PDB files and labelling interface residues...")
    df = build_dataset(pdb_dir=PDB_DIR, output_csv=OUTPUT_CSV)

    if df.empty:
        logger.error("Dataset is empty. Exiting.")
        exit(1)

    # ── 3. Print statistics ───────────────────────────────────────────────────
    print_dataset_stats(df)

    # ── 4. Save to HDF5 for efficient training ────────────────────────────────
    logger.info("Step 3: Saving to HDF5...")
    save_to_hdf5(df, output_hdf5=OUTPUT_H5)

    # ── 5. Save the PyTorch Dataset class for later ───────────────────────────
    logger.info("Step 4: Writing dataset.py...")
    with open("./dataset.py", "w") as f:
        f.write(build_pytorch_dataset_class().strip())
    logger.info("Saved dataset.py — use this after computing ESM-2 embeddings.")

    # ── 6. Sanity check: show a few interface residues ────────────────────────
    print("\nSample interface residues:")
    print(df[df["is_interface"] == 1][["pdb_id", "chain_id", "residue_index", "resname", "aa"]].head(10).to_string(index=False))

    print("\nSample non-interface residues:")
    print(df[df["is_interface"] == 0][["pdb_id", "chain_id", "residue_index", "resname", "aa"]].head(10).to_string(index=False))

    print("\n✓ Data pipeline complete.")
    print(f"  Labels CSV : {OUTPUT_CSV}")
    print(f"  HDF5 file  : {OUTPUT_H5}")
    print(f"  Next step  : Call BioNeMo ESM-2 NIM API on each sequence to get [L×1280] embeddings,")
    print(f"               save as a .pkl dict, then use PPIDataset in dataset.py for training.")