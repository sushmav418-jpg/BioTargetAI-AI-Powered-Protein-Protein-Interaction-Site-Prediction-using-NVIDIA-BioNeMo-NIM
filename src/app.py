"""
BioTargetAI — Phase 3b: Gradio UI
===================================
Talks to the FastAPI backend to show predictions, residue scores,
and a colour-coded 3D protein viewer via py3Dmol.

Run AFTER starting the FastAPI backend:
  pip install gradio requests py3Dmol biopython
  python src/app.py

Deploy to HF Spaces:
  Upload app.py + requirements.txt to a new HF Space (Gradio SDK)
  Set BACKEND_URL env var to your FastAPI server URL
"""

import json
import os
import re
import requests
import gradio as gr

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

# ─────────────────────────────────────────────
# SAMPLE SEQUENCES (for the demo dropdown)
# ─────────────────────────────────────────────

SAMPLES = {
    "Ubiquitin (76 aa)":
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    "Barnase (110 aa)":
        "AQVINTFDGVADYLQTYHKLPDNYITKSEAQALGWVASKGNLADVAPGKSIGGDIFSNREGKLPGKSGRTWREADINYTSGFRNSDRILYSSDWLIYKTTDHYQTFTKIR",
    "Lysozyme (129 aa)":
        "KVFGRCELAAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
}

# ─────────────────────────────────────────────
# PY3DMOL HTML — renders a coloured 3D protein
# from a PDB ID with residues coloured by score
# ─────────────────────────────────────────────

def build_3d_viewer_html(pdb_id: str, scores: list[float], threshold: float) -> str:
    """
    Returns an HTML string that embeds a py3Dmol viewer.
    Residues are coloured: red = high interface probability,
    blue = low interface probability (gradient via score).
    """
    # Build colour spec: residue index → hex colour
    def score_to_hex(s: float) -> str:
        s = max(0.0, min(1.0, s))
        # Blue (low) → Red (high)
        r = int(255 * s)
        b = int(255 * (1 - s))
        return f"#{r:02x}00{b:02x}"

    colour_spec = json.dumps({
        str(i + 1): score_to_hex(s)
        for i, s in enumerate(scores)
    })

    html = f"""
<!DOCTYPE html>
<html>
<head>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.3/3Dmol-min.js"></script>
  <style>
    body {{ margin:0; background:#0f0f0f; }}
    #viewer {{ width:100%; height:420px; position:relative; }}
    #legend {{ position:absolute; bottom:12px; right:12px; background:rgba(0,0,0,.7);
               padding:8px 12px; border-radius:8px; font:12px sans-serif; color:#fff; }}
    .leg-row {{ display:flex; align-items:center; gap:6px; margin:4px 0; }}
    .swatch {{ width:14px; height:14px; border-radius:3px; }}
  </style>
</head>
<body>
<div id="viewer">
  <div id="legend">
    <div class="leg-row"><div class="swatch" style="background:#ff0000"></div>Interface (high)</div>
    <div class="leg-row"><div class="swatch" style="background:#880044"></div>Interface (mid)</div>
    <div class="leg-row"><div class="swatch" style="background:#0000ff"></div>Non-interface</div>
  </div>
</div>
<script>
const viewer = $3Dmol.createViewer("viewer", {{backgroundColor:"#0f0f0f"}});
const scores = {json.dumps(scores)};
const threshold = {threshold};
const colourSpec = {colour_spec};

viewer.addModel();
$3Dmol.download("pdb:{pdb_id}", viewer, {{}}, function() {{
  viewer.setStyle({{}}, {{cartoon: {{color: "0x0000ff"}}}});

  // Colour each residue by prediction score
  for (const [resIdx, hexCol] of Object.entries(colourSpec)) {{
    viewer.setStyle(
      {{resi: resIdx}},
      {{cartoon: {{color: hexCol}},
       sphere: scores[parseInt(resIdx)-1] >= threshold
               ? {{color: hexCol, radius: 0.6, opacity: 0.7}}
               : {{}}
      }}
    );
  }}

  viewer.zoomTo();
  viewer.render();
}});
</script>
</body>
</html>"""
    return html

# ─────────────────────────────────────────────
# PREDICTION FUNCTION (called by Gradio)
# ─────────────────────────────────────────────

def predict(sequence_input: str, pdb_id: str, threshold: float) -> tuple:
    """
    1. Calls FastAPI /predict
    2. Formats results
    3. Builds 3D viewer HTML
    """
    seq = sequence_input.strip().upper()

    if not seq:
        return "Please enter a protein sequence.", "", "", None

    # ── Call FastAPI backend ──────────────────────────────────────────────────
    try:
        resp = requests.post(
            f"{BACKEND_URL}/predict",
            json={"sequence": seq, "threshold": float(threshold)},
            timeout=120
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.ConnectionError:
        return (
            "Cannot connect to the backend server.\n"
            "Make sure you started: uvicorn src.api:app --reload --port 8000",
            "", "", None
        )
    except Exception as e:
        return f"Error: {e}", "", "", None

    # ── Format summary text ───────────────────────────────────────────────────
    n_total     = data["length"]
    n_interface = data["n_interface"]
    confidence  = data["confidence"]
    val_mcc     = data["model_val_mcc"]
    sites       = data["predicted_sites"]

    summary = f"""Sequence length    : {n_total} residues
Interface residues : {n_interface} ({100*n_interface/n_total:.1f}%)
Mean confidence    : {confidence:.3f}
Decision threshold : {threshold}
Model val MCC      : {val_mcc:.3f}  (trained on 50 PDB complexes)"""

    # ── Format residue table ──────────────────────────────────────────────────
    scores = data["scores"]
    table_rows = []
    for i, s in enumerate(scores):
        label = "INTERFACE" if i in sites else "non-interface"
        table_rows.append(f"{i+1:>6}  {seq[i]}  {s:.4f}  {label}")

    residue_table = "Residue  AA  Score   Label\n" + "-"*40 + "\n" + "\n".join(table_rows)

    # ── Build 3D viewer HTML ──────────────────────────────────────────────────
    pdb = pdb_id.strip().upper() if pdb_id.strip() else None
    viewer_html = ""
    if pdb and len(pdb) == 4:
        viewer_html = build_3d_viewer_html(pdb, scores, float(threshold))

    return summary, residue_table, viewer_html

def load_sample(sample_name: str) -> str:
    return SAMPLES.get(sample_name, "")

# ─────────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────────

with gr.Blocks(
    title="BioTargetAI — PPI Site Predictor",
    theme=gr.themes.Soft(),
) as demo:

    gr.Markdown("""
# BioTargetAI — Protein–Protein Interaction Site Predictor
**Predict interface residues using ESM-2 650M embeddings + focal-loss MLP classifier**

Built with NVIDIA BioNeMo ESM-2 | Test AUC-ROC: 0.88 | Test MCC: 0.46
""")

    with gr.Row():
        with gr.Column(scale=3):
            sample_dd = gr.Dropdown(
                choices=list(SAMPLES.keys()),
                label="Load sample sequence",
                value=None
            )
            sequence_box = gr.Textbox(
                label="Protein sequence (FASTA or raw amino acids)",
                placeholder="MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
                lines=4
            )
            sample_dd.change(load_sample, inputs=sample_dd, outputs=sequence_box)

        with gr.Column(scale=1):
            pdb_id_box = gr.Textbox(
                label="PDB ID for 3D viewer (optional)",
                placeholder="e.g. 1A2K",
                value="1A2K"
            )
            threshold_slider = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.4,
                step=0.05,
                label="Decision threshold",
                info="Lower = more predicted interface residues"
            )
            predict_btn = gr.Button("Predict Interface Residues", variant="primary")

    with gr.Row():
        summary_box = gr.Textbox(
            label="Prediction summary",
            lines=7,
            interactive=False
        )

    with gr.Row():
        with gr.Column():
            residue_table_box = gr.Textbox(
                label="Per-residue scores",
                lines=15,
                interactive=False
            )
        with gr.Column():
            viewer_box = gr.HTML(
                label="3D structure viewer (coloured by interface probability)"
            )

    predict_btn.click(
        fn=predict,
        inputs=[sequence_box, pdb_id_box, threshold_slider],
        outputs=[summary_box, residue_table_box, viewer_box]
    )

    gr.Markdown("""
---
**How to read the 3D viewer**: Red residues = high interface probability.
Blue = non-interface. Sphere markers appear at predicted interface sites.
Enter any 4-letter PDB code to load its structure.

**Model details**: 3-layer MLP (1280→512→256→128→1) trained on 50 PDB heterodimer complexes.
ESM-2 650M per-residue embeddings. Focal loss (α=0.85, γ=2.0) for class imbalance.
""")

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )