# RoAI Extreme
## A generative language model for the TI-Nspire CX II-T CAS

Native C inference · Ndless OS 6.2.0.333 target · completely offline after export.

This is a source project, not a pretrained assistant. It implements a
decoder-only Transformer that predicts new tokens instead of selecting canned
responses. The full configuration has 96,912,000 trainable parameters. The
download includes an **untrained** tiny model fixture for testing the runtime.

### Specification

| Preset | Parameters | Vocabulary | Layers | Width / heads | Context | Weight file |
|---|---:|---:|---:|---:|---:|---:|
| smoke | 123,200 | 320 | 2 | 64 / 4 | 64 | 68.8 KiB |
| lite | 5,836,032 | 4,096 | 6 | 256 / 4 | 256 | 3.14 MiB |
| extreme | 96,912,000 | 28,000 | 16 | 640 / 8 | 512 | 52.06 MiB |

The model uses learned absolute positions, pre-RMSNorm, multi-head causal
attention, ReLU feedforward layers and tied token embeddings/output projection.
Matrices are symmetric INT4 (64 weights per block; one FP32 scale and 32 packed
bytes). RMSNorm scales remain FP32. The cache stores INT8 keys/values with one
FP32 scale per head and time step. Extreme's cache alone is 10.5 MiB. The native
engine never loads full matrices: it reads small 32 KiB tiles from storage.
The desktop full-size synthetic test reported 11.90 MiB of tracked allocations,
not the calculator's actual system-wide usage.

## 1. Get a calculator executable — no WSL required

1. Extract this ZIP on your PC. Create a new GitHub repository.
2. Upload the **contents** of this folder to its root, including the hidden
   `.github/workflows/build.yml` directory. Ensure Makefile, nspire/, roai/
   and .github/ are siblings. Do not upload large work/ or deploy/ folders.
3. On GitHub, open Actions, choose **RoAI Extreme - test and build Ndless**,
   and run it manually (workflow_dispatch). It also runs on source pushes.
4. The portable job tests C and runs four tiny CPU training steps. The Ndless
   job installs the SDK and builds a native ARM executable.
5. If the jobs pass, download the artifact **RoAI-Extreme-Ndless-smoke**.
   It contains RoAI_Extreme.tns plus two untrained test files. The separate
   tiny-pipeline-test-weights artifact is only a tiny training-pipeline result,
   not a useful chatbot.

If you already have the Ndless SDK on Linux, run `make ndless` from the root.
The executable is build/RoAI_Extreme.tns. The workflow uses the public
Ziyang-Bai/setup-ndless action at v1; review and pin actions/SDK revisions for
reproducible builds.

### Transfer to your CX II-T CAS

Use your usual authorized TI transfer application. Target is Ndless r2023 on
OS 6.2.0.333. Keep a backup of important calculator documents before testing.
Create a **RoAI** folder on the calculator and put these files together:

- RoAI_Extreme.tns — **from the successful Ndless build**
- roai_model.tns — matching exported model or supplied smoke fixture
- roai_tokenizer.tns — matching tokenizer
- If split export is used, all roai_model.00.tns, .01.tns, etc. parts.

Launch RoAI_Extreme.tns. The program resolves these filenames beside itself,
with /documents/RoAI/ as a fallback. A history file appears after the first
turn. The two model/tokenizer .tns files are binary assets, not executable
programs; don't open them individually. A large single-file transfer may not
work with every TI transfer program; use split export if necessary.

**The included smoke fixture is random and intentionally untrained.** Its
responses may look like nonsense. Test the loading, math, generation, ESC,
history and timing first. Then train and export your own model.

## 2. Train on Windows (RX 7600)

Install 64-bit Python 3.12 separately if your system only has Python 3.13.
Update the Radeon graphics driver. DirectML is the experimental Windows GPU
backend used here: RX 7600 supports the relevant DirectX family, but the actual
model training depends on the installed driver and supported operators.
The official AMD native Windows ROCm support matrix does not list RX 7600,
so this project does **not** assume official ROCm support on that card.

In PowerShell, from the project root, run the setup script:

```powershell
.\setup_windows.ps1 -Backend directml
.\train_smoke.ps1 -Backend directml -Steps 200
```

Alternatively, use the direct commands below (no activation required):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-directml.txt
.\.venv\Scripts\python.exe -c "import torch,torch_directml; d=torch_directml.device(); x=torch.ones(2,device=d,requires_grad=True); (x*x).sum().backward(); print(x.grad.cpu())"
.\.venv\Scripts\python.exe -m roai.prepare --seed-data --out work/smoke
.\.venv\Scripts\python.exe -m roai.tokenizer --preset smoke --train work/smoke/train.jsonl --out work/smoke/tokenizer.json
.\.venv\Scripts\python.exe -m roai.train --preset smoke --work work/smoke --device directml --steps 200 --batch 2 --accum 1
.\.venv\Scripts\python.exe -m roai.validate --checkpoint work/smoke/best.pt --val work/smoke/val.jsonl --int4
.\.venv\Scripts\python.exe -m roai.export --checkpoint work/smoke/best.pt --out deploy/smoke
```

For CPU fallback use a fresh environment instead of mixing Torch installation
types, install requirements-cpu.txt, and change --device directml to --device cpu.
The `--device auto` option selects CUDA if available, otherwise CPU; it does
not auto-detect DirectML. The `--device cuda` option is also usable with a
compatible ROCm PyTorch installation (PyTorch HIP uses the cuda namespace).

On DirectML, the model uses ordinary matmul + softmax rather than fused
attention, AdamW with foreach disabled, and gradient accumulation. It does not
assume CUDA, FP16, compile, Flash Attention or unsupported fused kernels.
The initial device test is only a basic backward pass, not a guarantee that all
operators will run on your setup. If a DirectML operator fails, use CPU for
the smoke test and consult the DirectML driver/operator support.

## 3. Train the full Extreme model

Supply a substantial, diverse, UTF-8 corpus (see data/README.md). Do not try
using the 400-ish smoke records for Extreme. The BPE trainer deliberately fails
if the data cannot supply all 28,000 distinct tokens. It preserves all 256 byte
values so unseen words, mixed languages and punctuation can still be encoded.

Example using your own corpus files:

```powershell
.\train_extreme.ps1 -Corpus @("data/my_corpus.txt","data/my_chats.jsonl") -Backend directml -Steps 1000 -SeqLen 128 -Split
```

Or build stages separately:

```powershell
.\.venv\Scripts\python.exe -m roai.prepare --out work/extreme data/my_corpus.txt data/my_chats.jsonl
.\.venv\Scripts\python.exe -m roai.tokenizer --preset extreme --train work/extreme/train.jsonl --out work/extreme/tokenizer.json
.\.venv\Scripts\python.exe -m roai.train --preset extreme --work work/extreme --device directml --steps 1000 --batch 1 --accum 4 --seq-len 128 --mode all
.\.venv\Scripts\python.exe -m roai.validate --checkpoint work/extreme/best.pt --val work/extreme/val.jsonl
.\.venv\Scripts\python.exe -m roai.validate --checkpoint work/extreme/best.pt --val work/extreme/val.jsonl --int4
.\.venv\Scripts\python.exe -m roai.export --checkpoint work/extreme/best.pt --out deploy/extreme --split-mib 8
```

Training recommendations:
- Start with smoke, then lite; only then use Extreme.
- A 100M model trained from scratch needs a substantial corpus and compute.
  Millions of diverse tokens offer a starting experiment, not a quality
  guarantee; 1000 steps is a hardware test, not adequate pretraining by itself.
  Serious pretraining can require far more data, time and repeated validation.
- Use `--mode text` for pretraining, then `--mode chat` for assistant-only
  supervision, or `--mode all` for a mixed corpus. Train the tokenizer on the
  combined training split once and retain it for both stages.
- Start with a shorter training length for VRAM tests. Later continue at
  --seq-len 256 and 512 to train the longer learned positions. Longer chats
  than the selected length are skipped with a count.
- --resume work/extreme/last.pt restores **model weights only**, deliberately
  starts a fresh optimizer and local step counter; preserve checkpoints if
  you want exact historical results. Only load checkpoints you trust.
- Increase --steps after a successful short run; use --accum for greater
  effective batch size. A GPU training speed/time or 8 GB VRAM fit is not
  guaranteed. CPU training will be slower.
- The simple trainer/tokenizer keep prepared examples and word statistics in
  RAM. For very large corpora, prepare/manage shards on the PC and reuse the
  same tokenizer; this is not a production-scale distributed pretrainer.
- Validation reports held-out token NLL and perplexity. --int4 validates
  dequantized INT4 weights in PyTorch; the native runtime additionally uses
  INT8 KV, tested separately against a NumPy incremental reference.
- Conversation quality is not accuracy on a fixed intent list. Evaluate
  independent English/Turkish prompts, mathematical errors, repeated turns and
  hallucinations manually. Small models generate unreliable text.

Export emits a model and tokenizer pair. `--split-mib 8` emits a tiny manifest
plus 7 transfer-sized model chunks for Extreme. The full weights consume
52.06 MiB plus tokenizer and filesystem overhead; your stated 96 MB free
storage is theoretically sufficient, but verify actual free space before
transfer. Use a clean deploy directory and copy only one matching set. The
program reads parts individually; it does not join them into a second model.

## 4. Native controls

| Command | Behavior |
|---|---|
| Enter ordinary message | Generate novel tokens, using retained context |
| ESC held during generation | Cancel prefill or decode at next matrix tile |
| :limit 16 | Max generated tokens (must fit context) |
| :temp 0 | Greedy decoding; 0.75 default top-32 sampling |
| :history | Show current retained conversation |
| :clear | Clear saved context |
| :stats | Tracked heap and context/cached-token usage |
| :calc sqrt(3492) | Native numeric evaluation (radians for trig) |
| :cas expand((x+1)^3) | Instructions to evaluate with TI CAS |
| :cas-result expand((x+1)^3) = x^3+3*x^2+3*x+1 | Add a manually supplied result to chat context |
| :roio status | Inert robotics interface status |
| :quit | Exit |

The prompt is decoded with cached keys and values retained between turns.
The oldest complete turns are removed as needed. The history file stores
token IDs, not an unlimited transcript, and is tied to the tokenizer hash.
It is local and unencrypted; don't store private information in it.
The runtime reports token count and elapsed speed at completion (plus live
progress during calculator generation). On Windows/Linux host, Ctrl+C
interrupts inference. On calculator, ESC polling occurs inside matrix tiles.
If the screen shows unreadable Unicode, the native console transliterates
common Turkish letters to ASCII and substitutes '?' for unsupported glyphs.
The tokenizer and stored history retain UTF-8 bytes.

### Actual CAS vs numeric calculator

:calc is built-in numeric expression parsing, not symbolic algebra or TI CAS.
The separate integrations/RoAI_CAS.lua is a TI-Lua companion script using the
documented math.evalStr API. Open it in the TI-Nspire computer software's Lua
script editor, save it as a Lua document, evaluate the expression there, and
manually type the result back into RoAI with :cas-result. You can instead use
the standard TI Calculator app. A direct native TI CAS API/IPC bridge is not
implemented or confirmed; the separate Lua companion is also not device tested.

### Future RoIO

nspire/roio.c is a deliberately inactive extension point: :roio status
returns diagnostics and other commands are rejected. There is no USB driver,
Hub emulation, motor output, autonomous movement or hardware access. Future
hardware integration requires a separate verified transport and explicit
user-command validation; generated chat text must never directly drive motors.

## 5. Verify on a desktop

On Linux with GCC and Python + NumPy:

```sh
make host
python -m tests.smoke
python -m tests.extreme_shape
python -m tests.fixture
./build/roai --dir smoke_fixture
```

After trained export:
```sh
./build/roai --dir deploy/smoke
python -m tests.training_parity work/smoke/best.pt
```

Read docs/TEST_REPORT.md for what was actually tested and what was not.
See docs/FORMAT.md for the binary protocol.

## Project tree
```text
roai/          data prep, BPE, PyTorch model, trainer, validator, exporter
nspire/        native streaming inference, tokenizer, console, math, RoIO stub
tests/         portable NumPy tests, extreme shape stress test, smoke fixture maker
smoke_fixture/ tiny untrained .tns assets for device testing
integrations/  optional TI Lua math server companion
data/          example corpus schema
docs/          format and verification notes
.github/       GitHub Actions portable tests + Ndless ARM build
Makefile       portable host and Ndless targets
```

## External technical references

- Ndless project (OS compatibility and SDK): https://github.com/ndless-nspire/Ndless
- SDK setup action: https://github.com/Ziyang-Bai/setup-ndless
- Microsoft DirectML: https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-windows
- AMD Windows GPU support: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html
- TI Lua Scripting API (math.evalStr): https://education.ti.com/~/media/4A9A2F6B391A49E4BE07B606F699189A

This source is independent of Texas Instruments and Ndless. No third-party
model weights or external training corpus are included. The project does not
modify the operating system or exam mode.
