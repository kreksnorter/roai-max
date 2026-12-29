param([ValidateSet("directml","cpu","cuda","auto")][string]$Backend = "directml",[int]$Steps = 100)
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
function Run-RoAI {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "RoAI step failed." }
}
Run-RoAI -m roai.prepare --seed-data --out work/smoke
Run-RoAI -m roai.tokenizer --preset smoke --train work/smoke/train.jsonl --out work/smoke/tokenizer.json
Run-RoAI -m roai.train --preset smoke --device $Backend --work work/smoke --steps $Steps --batch 2 --accum 1 --eval-every 50
Run-RoAI -m roai.validate --checkpoint work/smoke/best.pt --val work/smoke/val.jsonl --int4
Run-RoAI -m roai.export --checkpoint work/smoke/best.pt --out deploy/smoke
