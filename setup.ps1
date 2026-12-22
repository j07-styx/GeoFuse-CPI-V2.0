param([switch]$Raw, [switch]$Replay)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw 'Python launcher not found. Install Python 3.11 and enable the py launcher.' }
py -3.11 --version
if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 is required.' }
if (-not (Test-Path '.venv\Scripts\python.exe')) { py -3.11 -m venv .venv }
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
# Pin the CPU wheel explicitly so a fresh machine does not pull CUDA runtimes.
& $python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'CPU PyTorch installation failed' }
& $python -m pip install -r inference/requirements-inference.txt
if ($LASTEXITCODE -ne 0) { throw 'V2.0 inference dependencies failed' }
if ($Replay) {
    & $python -m pip install -r requirements-replay.txt
    if ($LASTEXITCODE -ne 0) { throw 'Replay dependencies failed' }
}
& $python scripts/prepare_inference_assets.py
if ($LASTEXITCODE -ne 0) { throw 'Frozen V2.0 asset extraction/hash verification failed' }
if ($Raw) {
    & $python scripts/download_esm2_weights.py
    if ($LASTEXITCODE -ne 0) { throw 'ESM-2 download/hash verification failed' }
    & $python scripts/verify_frozen_inference.py --raw
} else {
    & $python scripts/verify_frozen_inference.py
}
if ($LASTEXITCODE -ne 0) { throw 'V2.0 inference verification failed' }
if ($Replay) {
    & $python reproduce.py --inference-only
    if ($LASTEXITCODE -ne 0) { throw 'OpenBind prediction parity failed' }
    & $python reproduce_biolip3.py --inference-only
    if ($LASTEXITCODE -ne 0) { throw 'BioLiP3 prediction parity failed' }
}
Write-Host ''
Write-Host 'GeoFuse-CPI V2.0 setup and requested checks completed successfully.'
Write-Host 'Example: .\.venv\Scripts\python.exe inference\predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --fasta examples\AAK1.fasta --assay davis'
