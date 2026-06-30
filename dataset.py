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