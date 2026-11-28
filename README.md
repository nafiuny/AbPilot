# AbPilot: Antigen-Specific CDRH3 Sequence Design via Epitope-Aware Diffusion

## Overview
This repository contains the code and data for the AbPilot model, a diffusion-based generative framework for designing CDR-H3 sequences with enhanced developability properties. The model leverages frozen protein language models (IgBERT and ESM2) and a trainable ASEA Module with cross-attention to condition the design on antigen epitopes.

## Key Features
- **Epitope-Aware Design**: Predicts and injects epitope information into the generative process.
- **Multi-Objective Screening**: Filters designed sequences based on Humanness, Solubility, Expression, and Binding Affinity (ΔΔG).
- **Experimental Validation**: Integrates FoldX for binding energy estimation and provides scripts for structural analysis.

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/nafiuny/AbPilot.git
   cd AbPilot

2. Install dependencies:
   ```bash
   pip install -r requirements.txt

## Usage
1. Training
   ```bash
   python main.py --run train --checkpoint output/model/checkpoints/last.ckpt

2. Inference:
2. Inference
   ```bash
   python main.py --run generate --checkpoint output/model/checkpoints/last.ckpt --num_samples 100
