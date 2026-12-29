param([ValidateSet("directml","cpu")][string]$Backend = "directml")
$ErrorActionPreference = "Stop"
# Use Python 3.12; DirectML wheels do not necessarily support Python 3.13+.
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Install 64-bit Python 3.12 first." }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip setup failed" }
& $py -m pip install -r "requirements-$Backend.txt"
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
if ($Backend -eq "directml") {
    & $py -c "import torch, torch_directml; d=torch_directml.device(); x=torch.ones(2,device=d,requires_grad=True); (x*x).sum().backward(); print('DirectML test:',x.grad.cpu())"
    if ($LASTEXITCODE -ne 0) { throw "DirectML test failed. Check drivers or use a separate CPU environment." }
}
Write-Host "Setup complete. Run train_smoke.ps1 with -Backend $Backend."
