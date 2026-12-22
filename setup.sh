#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
RAW=0
REPLAY=0
for arg in "$@"; do
  case "$arg" in
    --raw) RAW=1 ;;
    --replay) REPLAY=1 ;;
    *) echo "Unknown option: $arg (use --raw and/or --replay)" >&2; exit 2 ;;
  esac
done
PYTHON_BIN="${PYTHON:-python3.11}"
"$PYTHON_BIN" --version
if [[ ! -x .venv/bin/python ]]; then "$PYTHON_BIN" -m venv .venv; fi
.venv/bin/python -m pip install --upgrade pip
# Pin the CPU wheel explicitly; avoid installing CUDA runtimes for CPU inference.
.venv/bin/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r inference/requirements-inference.txt
if [[ "$REPLAY" == "1" ]]; then
  .venv/bin/python -m pip install -r requirements-replay.txt
fi
.venv/bin/python scripts/prepare_inference_assets.py
if [[ "$RAW" == "1" ]]; then
  .venv/bin/python scripts/download_esm2_weights.py
  .venv/bin/python scripts/verify_frozen_inference.py --raw
else
  .venv/bin/python scripts/verify_frozen_inference.py
fi
if [[ "$REPLAY" == "1" ]]; then
  .venv/bin/python reproduce.py --inference-only
  .venv/bin/python reproduce_biolip3.py --inference-only
fi
printf '\nGeoFuse-CPI V2.0 setup and requested checks completed successfully.\n'
printf 'Example: .venv/bin/python inference/predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --fasta examples/AAK1.fasta --assay davis\n'
