param(
    [Parameter(Mandatory=$true)][string[]]$Corpus,
    [ValidateSet("directml","cpu","cuda","auto")][string]$Backend = "directml",
    [int]$Steps = 1000,
    [int]$SeqLen = 128,
    [string]$Mode = "all",
    [switch]$Split
)
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
function Run-RoAI {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "RoAI step failed." }
}
Run-RoAI -m roai.prepare --out work/extreme @Corpus
Run-RoAI -m roai.tokenizer --preset extreme --train work/extreme/train.jsonl --out work/extreme/tokenizer.json
Run-RoAI -m roai.train --preset extreme --device $Backend --work work/extreme --steps $Steps --batch 1 --accum 4 --seq-len $SeqLen --mode $Mode
Run-RoAI -m roai.validate --checkpoint work/extreme/best.pt --val work/extreme/val.jsonl --mode $Mode --int4
if ($Split) {
    Run-RoAI -m roai.export --checkpoint work/extreme/best.pt --out deploy/extreme --split-mib 8
} else {
    Run-RoAI -m roai.export --checkpoint work/extreme/best.pt --out deploy/extreme
}
