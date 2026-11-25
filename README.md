# Moroccan Math AI Tutor (Backend API)

A specialized mathematical reasoning backend built on **Qwen 2.5 7B Instruct** and fine-tuned with **Unsloth + QLoRA** to follow official Moroccan secondary education grading methodology and proof structure (*La Rédaction Marocaine*).

## Target Tracks
- `1ere_bac_sc_math` (1ère Bac Sciences Mathématiques)
- `2eme_bac_sc_math` (2ème Bac Sciences Mathématiques)
- `2eme_bac_sc_phys` (2ème Bac Sciences Physiques)

## Architecture Overview
- **Base Model:** `Qwen/Qwen2.5-7B-Instruct`
- **Fine-Tuning Approach:** QLoRA (4-bit quantization + LoRA adapters) trained on cleaned Moroccan math exercises and official solutions.
- **API Layer:** FastAPI (`api.py`) exposing `/health` and `/solve` endpoints.

## Local / Private Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt