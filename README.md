# BioTargetAI-AI-Powered-Protein-Protein-Interaction-Site-Prediction-using-NVIDIA-BioNeMo-NIM
An end-to-end computational drug discovery framework that predicts protein–protein interaction (PPI) interface residues using NVIDIA BioNeMo ESM-2 embeddings, deep learning, SHAP explainability, pocket detection, and virtual screening.
# BioTargetAI — AI-Powered Protein–Protein Interaction Site Prediction using NVIDIA BioNeMo NIM

[![HuggingFace Space](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-blue)](https://sushma2418-biotargetai.hf.space)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> **An end-to-end AI drug discovery platform** that predicts protein–protein interaction (PPI) interface residues using NVIDIA BioNeMo ESM-2 650M embeddings, a focal-loss residue-level MLP classifier, and an interactive 3D molecular visualisation interface.

---

## 🔴 Live Demo

**[https://sushma2418-biotargetai.hf.space](https://sushma2418-biotargetai.hf.space)**

Paste any protein sequence → get per-residue interface probability scores → visualise on 3D structure.

---

## Results

| Metric | Value |
|--------|-------|
| Test AUC-ROC | **0.8826** |
| Test MCC | **0.4606** |
| Test F1 | **0.4673** |
| Recall | **0.8344** |
| Training data | 50 PDB heterodimer complexes |
| Model | 3-layer MLP on ESM-2 650M embeddings |

---

## Architecture


Protein FASTA sequence
        │
        ▼
ESM-2 650M (facebook/esm2_t33_650M_UR50D)
Per-residue embeddings [L × 1280]
        │
        ▼
3-layer Residual MLP
(1280 → 512 → 256 → 128 → 1)
Focal Loss (α=0.85, γ=2.0)
        │
        ▼
P(interface) per residue [L]
        │
        ▼
Gradio UI + py3Dmol 3D Viewer
Residues coloured red (interface) → blue (non-interface)




## Project Structure


BioTargetAI/
├── src/
│   ├── dips_parser.py      # Phase 1 — PDB parsing + interface labelling
│   ├── esm2_caller.py      # Phase 1b — ESM-2 embedding generation
│   ├── train.py            # Phase 2 — MLP training with focal loss
│   ├── dataset.py          # PyTorch Dataset class
│   ├── api.py              # FastAPI backend (local use)
│   └── app.py              # Gradio UI (local use)
├── data/
│   ├── pdb_files/          # Downloaded PDB structures
│   ├── ppi_labels.csv      # Parsed interface residue labels
│   └── ppi_dataset.h5      # HDF5 dataset
├── checkpoints/
│   └── best_model.pt       # Trained model weights
├── plots/
│   └── training_curves.png # Loss / MCC / AUC curves
├── notebooks/              # Exploration notebooks
├── requirements.txt
└── README.md




## Quickstart

### 1. Clone and set up environment

bash
git clone https://github.com/sushmav418-jpg/BioTargetAI-AI-Powered-Protein-Protein-Interaction-Site-Prediction-using-NVIDIA-BioNeMo-NIM.git
cd BioTargetAI-AI-Powered-Protein-Protein-Interaction-Site-Prediction-using-NVIDIA-BioNeMo-NIM

python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt


---

### Phase 1 — Data Pipeline

Downloads 50 PDB heterodimer complexes from RCSB, parses protein chains with BioPython, labels interface residues (within 8Å between chains), and saves to HDF5.

```bash
python src/dips_parser.py


**Expected output:**
```
Total PDB complexes : 50
Total chain pairs   : 362
Total residues      : 72,618
Interface residues  : 5,380 (7.4%)
Non-interface       : 67,238 (92.6%)
Avg chain length    : 189 residues
Saved HDF5 dataset to ./data/ppi_dataset.h5


---

### Phase 1b — ESM-2 Embeddings

Generates per-residue ESM-2 650M embeddings for all 362 chain pairs using the HuggingFace `transformers` library. Downloads model weights (~2.5 GB) on first run.

bash
# Test one sequence first (recommended)
python src/esm2_caller.py --test

# Full run — all 362 sequences (~20-40 min on CPU)
python src/esm2_caller.py
```

**Expected output:**
```
Sequences requested : 362
Embeddings saved    : 362
Success rate        : 100.0%
Sample shape        : (124, 1280)
Std                 : 0.2685   ← real ESM-2 output (not ~1.0 mock)


---

### Phase 2 — Training

Trains a 3-layer residual MLP on the ESM-2 embeddings with focal loss to handle class imbalance (~7.4% interface residues). Saves best checkpoint by validation MCC.

bash
python src/train.py


**Expected output:**

Epoch 001/50 | Train Loss: 0.0322  MCC: 0.130 | Val MCC: 0.237  AUC: 0.787
Epoch 006/50 | Train Loss: 0.0179  MCC: 0.391 | Val MCC: 0.342  AUC: 0.839
...
Early stopping at epoch 27

TEST RESULTS
AUC-ROC   : 0.8826
MCC       : 0.4606
F1        : 0.4673
Recall    : 0.8344


Training curves saved to `plots/training_curves.png`.

---

### Phase 3 — Local Demo

**Terminal 1 — FastAPI backend:**
bash
pip install fastapi uvicorn
uvicorn src.api:app --reload --port 8000


**Terminal 2 — Gradio UI:**
bash
pip install gradio
python src/app.py


Open `http://127.0.0.1:7860` in your browser.

---

### Phase 3 — HuggingFace Spaces Deploy

The HF Spaces version runs FastAPI and Gradio in a single process. Upload these 3 files to your HF Space:

| File | Description |
|------|-------------|
| `app.py` | Merged single-file deployment |
| `best_model.pt` | Trained model checkpoint |
| `requirements.txt` | Dependencies |

Live at: **[https://sushma2418-biotargetai.hf.space](https://sushma2418-biotargetai.hf.space)**

---

## Key Design Decisions

| Decision | Reason |
|----------|--------|
| ESM-2 650M via HuggingFace | Same weights as NVIDIA BioNeMo NIM, no API dependency |
| Focal Loss (α=0.85, γ=2.0) | Handles 7.4% interface class imbalance — down-weights easy negatives |
| MCC as primary metric | Best metric for imbalanced binary classification — F1 ignores true negatives |
| Cα atoms for interface detection | 8x faster than all-atom; standard in PPI literature |
| Residual MLP blocks | Skip connections prevent gradient vanishing; model learns residual corrections over ESM-2 |
| Decision threshold 0.4 | Lowered from 0.5 to recover more true interface residues given class imbalance |

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Protein embeddings | ESM-2 650M (facebook/esm2_t33_650M_UR50D) |
| Structure parsing | BioPython, PDB/DIPS dataset |
| Deep learning | PyTorch, focal loss, AdamW + cosine LR |
| Data | HDF5 (h5py), pandas |
| Evaluation | scikit-learn (AUC-ROC, MCC, F1) |
| API | FastAPI, uvicorn |
| UI | Gradio, py3Dmol |
| Deployment | HuggingFace Spaces |

---

## Roadmap

- [x] Phase 1 — PDB data pipeline + interface labelling
- [x] Phase 2 — ESM-2 embeddings + MLP classifier (AUC 0.88)
- [x] Phase 3 — FastAPI + Gradio UI + HF Spaces deployment
- [ ] Phase 4 — DiffDock virtual screening (binding pocket → drug ranking)
- [ ] Phase 5 — RAG literature agent (PubMed evidence per predicted target)
- [ ] Phase 6 — React + TailwindCSS dashboard + Docker deployment

---

## References

- [NVIDIA BioNeMo NIM](https://www.nvidia.com/en-us/clara/bionemo/)
- [ESM-2: Lin et al. 2023](https://www.science.org/doi/10.1126/science.ade2574)
- [DIPS Dataset](https://zenodo.org/record/4815267)
- [Focal Loss: Lin et al. 2017](https://arxiv.org/abs/1708.02002)
- [DiffDock: Corso et al. 2022](https://arxiv.org/abs/2210.01776)

---

## Author

**Sushma Venkatesh** — Final year B.Tech Computer Science, PES University, Bengaluru  
Building AI/ML systems at the intersection of deep learning and computational biology.

