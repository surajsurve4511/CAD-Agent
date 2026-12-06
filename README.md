# CAD-Agent — Open-Source Text-to-3D-CAD & 2D Engineering Drawing AI

[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CAD Engine: FreeCAD](https://img.shields.io/badge/CAD-FreeCAD%20TechDraw-green.svg)](https://www.freecad.org/)
[![Base Model: Qwen2.5-0.5B](https://img.shields.io/badge/LoRA-Qwen2.5--0.5B-purple.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24908130.svg)](https://doi.org/10.5281/zenodo.24908130)

> **Research Preprint:** *CAD-Agent: Deterministic Tool-Call Grounding for Joint 3D Parametric Solid and 2D Engineering Drawing Synthesis* — [Read PDF](paper/CAD_Agent_Paper.pdf) · [Zenodo DOI: `10.5281/zenodo.24908130`](https://doi.org/10.5281/zenodo.24908130) · [Colab T4 Notebook](paper/colab_benchmark.ipynb)

![CAD-Agent Architecture](docs/architecture.png)

**CAD-Agent** is a **free, open-source AI CAD automation framework** that trains a lightweight, CPU-friendly language model (`Qwen/Qwen2.5-0.5B-Instruct` via LoRA) to translate natural-language mechanical part descriptions into **deterministic sequences of 3D modeling and 2D engineering drawing tool calls** executed in **FreeCAD**.

One unified tool schema produces **parametric 3D solids** (`.FCStd`, `.step`) **and** **ISO/ANSI 2D orthographic TechDraw sheets** (`.dxf`, `.svg`)—with **zero proprietary CAD license fees** and **1:1 Model Context Protocol (MCP) compatibility**.

---

## Problem Statement & Societal Impact

### The Problem
1. **Expensive Proprietary CAD & Automation Seats:** Commercial CAD suites (SolidWorks, CATIA, NX) and their automation APIs cost thousands of dollars per seat per year, pricing out students, indie hardware builders, MSMEs, and open-hardware teams.
2. **Hallucination in Raw Text-to-Mesh AI:** Generating raw STL meshes or unverified Python scripts fails engineering tolerances, lacks parametric history, and cannot produce 2D manufacturing drawings (`.dxf` / `.step`).

### The Open-Source Solution
**CAD-Agent** replaces black-box mesh generation with **verifiable, tool-call-based CAD synthesis**:
- **Parametric Ground-Truth Dataset (`generate_dataset.py`):** Generates synthetic mechanical parts across 4 families (`bracket`, `plate`, `shaft`, `flange`) with exact analytic volumes, bounding boxes, and sheet-space 2D drawing layouts.
- **Deterministic Validation (`validate_dataset.py` & `check_dxf.py`):** Enforces zero sheet overflows, zero view overlaps, and strict first-angle/third-angle projection ordering (**3,000/3,000 rows verified, 0 failures**).
- **Swappable Backend Architecture (`tools.py`):** FreeCAD is the open-source default; any CAD kernel (e.g., CATIA, OpenCASCADE) can be plugged in by implementing the same tool schema.

---

## Theoretical Foundations & Engineering Design

1. **Tool-Call Trace Synthesis (Action-Space Grounding):**
   Instead of emitting brittle CAD macros, the model emits structured tool calls (`new_part`, `add_box`, `add_cylinder`, `fillet`, `add_hole`, `finish_part`, `create_drawing`, `set_title_block`, `add_view`, `export_drawing`) mapped 1:1 to an MCP-ready schema.
2. **Orthographic Projection & Sheet-Space Layout Arithmetic:**
   Defaults to **A3** paper and **ISO/India First-Angle Projection** (while supporting A4 and Third-Angle Projection). The model computes exact view center coordinates in millimeters from the sheet corner and selects the largest standard scale (`1:1`, `2:1`, `1:2`, `1:5`, `1:10`) that fits without overlap.
3. **Analytic Solid Verification:**
   Generated 3D solids are cross-checked against analytic volume and bounding-box expectations (`expect.json`, `report.json`).
4. **CPU-Accessible LoRA Supervised Fine-Tuning (`train_sft.py`):**
   Uses LoRA with gradient accumulation and resumable checkpoints so researchers and students can fine-tune on a standard laptop CPU without expensive GPU clusters.

---

## Pipeline Workflow

```mermaid
flowchart LR
    A[Natural Language Part Spec] --> B[Qwen2.5-0.5B LoRA / predict.py]
    B --> C[Tool-Call JSONL Trace]
    C --> D[validate_dataset.py / score_preds.py]
    D --> E[freecad_run.py / freecad_batch.py]
    E --> F[3D Solid: .FCStd & .step]
    E --> G[2D Drawing: .dxf & .svg]
    G --> H[check_dxf.py Automated QA]
```

---

## Feature Map & Verified Status

| Component | Purpose & Capabilities | Verified Status | File |
| :--- | :--- | :--- | :--- |
| **Unified Tool Schema** | 3D modeling + 2D TechDraw tool definitions & trace validator | **Verified** (3,000 rows, 0 failures) | [`tools.py`](tools.py) |
| **Parametric Dataset Generator** | Generates `bracket`, `plate`, `shaft`, `flange` with exact volume & layout | **Verified** (analytic volume cross-checked) | [`generate_dataset.py`](generate_dataset.py) |
| **Dataset & Layout Validator** | Checks sheet bounds, view overlaps, and first/third-angle order | **Verified** (`rows: 3000, failed: 0`) | [`validate_dataset.py`](validate_dataset.py) |
| **FreeCAD Executor & Batch Runner** | Executes traces in FreeCAD headless/CMD, exports `.FCStd`, `.step`, `.dxf`, `.svg` | **Verified** (60/60 rows across 4 families) | [`freecad_run.py`](freecad_run.py), [`freecad_batch.py`](freecad_batch.py) |
| **DXF Drawing QA** | Validates exported `.dxf` geometry and drawing integrity | **Implemented** | [`check_dxf.py`](check_dxf.py) |
| **CPU LoRA SFT Trainer** | Resumable PyTorch LoRA training loop with gradient accumulation | **Implemented** | [`train_sft.py`](train_sft.py) |
| **Inference & Scoring** | Generates predicted traces and scores accuracy against ground truth | **Implemented** | [`predict.py`](predict.py), [`score_preds.py`](score_preds.py) |
| **Sample Verified Output** | Pre-generated `.FCStd`, `.step`, `.dxf`, `.svg`, and `report.json` | **Included** | [`out1/`](out1/) |

---

## Quickstart

### 1. Generate & Validate the Dataset (CPU)
```bash
git clone https://github.com/surajsurve4511/CAD-Agent.git
cd CAD-Agent

python3 generate_dataset.py --n 6000 --out data
python3 validate_dataset.py data/*.jsonl
# Output: rows: 3000  failed: 0
```

### 2. Run FreeCAD Batch Execution
```bash
sudo apt install freecad
ROWS=data/test.jsonl OUT=batch_out freecad.cmd freecad_batch.py
python3 check_dxf.py --batch batch_out
```

### 3. Train LoRA Model Locally (CPU)
```bash
conda env create -p .conda-train -f environment-train.yml
conda activate "$PWD/.conda-train"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -r requirements-train.txt

# Smoke test, then full LoRA training
python train_sft.py --data data --out cad-agent-smoke --max_steps 5 --save_steps 5
python train_sft.py --data data --out cad-agent-lora --epochs 2

# Predict & score
python predict.py --adapter cad-agent-lora --n 100 --out preds.jsonl
python score_preds.py preds.jsonl
```

---

## Pending Work & Roadmap (Call for Contributors)

We welcome mechanical engineers, FreeCAD developers, and ML researchers to contribute:
- [ ] **Automated TechDraw Dimensioning (`add_dimension`):** Select projected edges in FreeCAD TechDraw to place linear/radial dimensions automatically.
- [ ] **Live MCP Server & Closed-Loop Multi-Turn RL:** Wrap `tools.py` in an MCP server so the LLM observes bounding-box/interference feedback after each step.
- [ ] **Sketch-and-Extrude Part Families:** Expand beyond primitives to arbitrary 2D constraint sketches, revolves, lofts, and sweeps.
- [ ] **CATIA / OpenCASCADE Backend:** Implement the same `tools.py` schema for additional CAD kernels.

See [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

---

## Legal, Licensing & Attribution

- **Open-Source License:** Licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)** — see [LICENSE](LICENSE).
  - Free for students, researchers, makers, and open-hardware communities.
  - Any distributed derivative or hosted text-to-CAD SaaS/API must remain open-source under AGPL-3.0 with attribution to **Suraj Prakash Surve**.
- **Research & Prior Art Citation:** See [CITATION.cff](CITATION.cff).
- **Commercial / Proprietary Licensing:** For closed-source commercial CAD integrations or enterprise consulting without AGPL-3.0 obligations, contact **Suraj Prakash Surve** (`@surajsurve4511` / [surajsurve4511.github.io](https://surajsurve4511.github.io)).

---

**Topics & Tags:** `#text-to-cad` `#cad-automation` `#freecad` `#llm-tool-calling` `#lora` `#qwen25` `#techdraw` `#dxf` `#step` `#mechanical-engineering` `#open-source-hardware` `#ai-cad`
