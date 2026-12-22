#!/usr/bin/env bash
# One-time setup on WSL2 Ubuntu / Linux / macOS:  bash setup_wsl.sh
set -e
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python src/check_env.py
echo "Activate later with:  source .venv/bin/activate"
