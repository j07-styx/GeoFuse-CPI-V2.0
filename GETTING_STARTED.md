# GeoFuse-CPI V2.0 — getting started

This guide applies **only to the frozen GeoFuse-CPI V2.0 repository**. It does not install or mix the later v6/V48 production service or other experimental architectures.

## Choose your task

| Goal | Command | Extra download |
|---|---|---|
| Install frozen V2.0 inference and verify checkpoint/assets | `setup.ps1` (Windows) or `bash setup.sh` | None beyond Python packages |
| Predict from raw SMILES + protein FASTA | Add `-Raw` / `--raw` | ESM-2 650M weights (~2.6 GB) |
| Replay frozen native benchmark predictions | Add `-Replay` / `--replay` | No affinity labels for inference-only parity |
| Recompute source-label benchmark metrics | See [benchmark replay](#benchmark-replay) | Original public source datasets |

## Requirements

- 64-bit Windows, macOS or Linux.
- Python **3.11** (reference environment: Python 3.11.9).
- Git and internet access for package/model/source downloads.
- CPU is supported; the documented raw 2D smoke path does not require a GPU.

## Install on Windows

From PowerShell in the repository root:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1
```

This creates an isolated `.venv`, installs the pinned V2.0 inference dependencies, extracts the bundled checkpoint and training-anchor archive, verifies all SHA-256 hashes, and runs the prepared-input software smoke test.

For raw SMILES + FASTA inference, including the checksum-verified ESM-2 650M weights:

```powershell
.\setup.ps1 -Raw
```

For exact OpenBind/BioLiP3 prepared-prediction parity:

```powershell
.\setup.ps1 -Replay
```

Options can be combined: `.\setup.ps1 -Raw -Replay`.

## Install on macOS / Linux

```bash
bash ./setup.sh
```

Optional raw input and replay modes:

```bash
bash ./setup.sh --raw
bash ./setup.sh --replay
bash ./setup.sh --raw --replay
```

## Run a prediction

After installation, activate the environment and run from the repository root.

Windows:
```powershell
.\.venv\Scripts\Activate.ps1
python inference/predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --fasta examples/AAK1.fasta --assay davis
```

macOS / Linux:
```bash
source .venv/bin/activate
python inference/predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --fasta examples/AAK1.fasta --assay davis
```

Assays: `davis`, `kiba`, `metz`. DAVIS and METZ outputs are pKd; KIBA is its own composite benchmark scale. These are model estimates, not experimental measurements. The raw 2D route does not use native 3D geometry.

## Benchmark replay

To verify frozen prepared predictions without accessing affinity labels:

```bash
python reproduce.py --inference-only
python reproduce_biolip3.py --inference-only
```

To recompute metrics against original public affinity sources, install replay dependencies and run:

```bash
python -m pip install -r requirements-replay.txt
python reproduce.py --archive data/OpenBind_EV-A71_2A.zip --out runs/openbind-reproduction.json
python reproduce_biolip3.py --source data/experiments_affinity.tsv --out runs/biolip3-reproduction.json
```

The scripts verify pinned SHA-256 source snapshots and compare recomputed metrics and intervals against frozen references. They use released prepared features and trained artifacts; they do **not** retrain the original V2.0 model or PerceiverCPI.

## What this release does not provide

- It is not a clean-room retraining package. The complete original raw training feature/label arrays, original 2D training script and every split manifest are not all present.
- ESM-2 weights are downloaded separately and SHA-256 verified.
- Native residual inference requires prepared, label-free arrays with x2d=(N,423) and real/shuffled/pocket=(N,704). It is not raw PDB/SDF docking.
- Predicted-structure preparation is an optional research workflow. Its docked-pose descriptor is not a validated 3D affinity correction.
- The auxiliary 128D input `g` is zero-filled by the raw wrapper; its original training-time provenance is unresolved.
- Published comparisons have explicit limits: DAVIS/KIBA/METZ use locally reproduced PerceiverCPI outputs; GenSPARC uses rounded published point estimates; external multi-target validation is not established.

Read [Reproducibility](docs/reproducibility.md), [Limitations](docs/limitations-and-claim-boundaries.md), [Data provenance](docs/data-provenance.md), and [NOTICE](NOTICE.md) before interpreting or redistributing results.

## Troubleshooting

- Confirm `python --version` reports Python 3.11.x.
- If an install fails, rerun the failed command from the activated `.venv`; do not install into system Python.
- If ESM-2 download is interrupted, rerun `python scripts/download_esm2_weights.py`; partial files are discarded and the checksum is checked.
- Do not use untrusted model checkpoints, pickle files, structures, or prepared feature archives.
