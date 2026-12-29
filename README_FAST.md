# RoAI Extreme FAST v2 — drop-in native update

**Keep your original trained weights and tokenizer.** No retraining, export,
or model transfer is necessary. This patch is compatible with RME1 and RMS1
model files from the original RoAI Extreme source ZIP.

## Install

1. Back up the original sources and calculator documents.
2. Extract this patch into the existing GitHub repository root, preserving
   paths. Replace nspire/inference.c, nspire/main.c, nspire/roai.h,
   tests/smoke.py and tests/extreme_shape.py. README_FAST.md is new.
3. Commit the changes, run the existing "RoAI Extreme - test and build Ndless"
   workflow, download the resulting calculator artifact after it succeeds.
4. Copy **only the newly compiled RoAI_Extreme.tns** to the calculator's RoAI
   folder. Replace the old executable. Do NOT transfer the bundled smoke
   model/tokenizer from the artifact or overwrite the trained assets.
5. Launch the executable. It should display "RoAI Extreme FAST v2".
6. Type /clear to clear the interrupted old test turn, /limit 1, then hello.
   This gives the shortest reasonable first-token benchmark. After that,
   try /limit 8. ESC interrupts inference; no automatic hardware control.

## Changes

- INT4 weights x blockwise dynamically quantized INT8 activations:
  signed integer multiply-accumulate within each 64-weight group, with
  float rescaling per group rather than floating point per weight.
  Branchless signed nibble decode and four-way unrolled inner loop.
- Causal layer-major prefill, up to eight new tokens at a time. Reads each
  weight matrix once per batch, keeping existing causal KV semantics.
- 128 KiB read tiles and sequential file-position tracking to avoid
  unnecessary fseek calls. Split model compatibility preserved.
- Up to 4 MiB default optional lazy cache of the first transformer weights,
  plus a small validity map. Allocates but does not preload; failed allocation
  falls back to streaming. /cache 0 disables it; /cache 1..12 changes it.
  More cache RAM is not necessarily available; leave default unless tested.
- Layer-by-layer progress bar during prefill; decoding shows layer 1,
  every four layers, and output-projection progress. No speed guarantee.
- Both / and : prefixes accepted. Default Extreme output limit reduced
  from 32 to 8. /limit 1 is useful for benchmarking first-token latency.
- /mode precise restores FP32 activation math (still INT4 weights/INT8 KV)
  for numerical comparisons; /mode fast enables the faster approximate path.
  Changing modes invalidates the KV cache.
- /stats displays tracked heap, retained context, weight-cache size, mode
  and logical file-read/cache-hit byte counts. These are not device-wide RAM
  or physical flash reads. /progress 0 suppresses progress, /progress 1 restores.
- Canceled empty turns are discarded instead of being retained as failed
  conversational turns; any partial cache entries are not committed.
- /history shows the saved response without intervening progress lines.

## Verification (desktop; not actual Nspire)
- Native portable C compiled with warnings-as-errors.
- Original precision reference max absolute error 0.00000036.
- Fast INT4 x INT8 reference comparison: relative L2 error 1.7956% vs
  NumPy quantized reference for deterministic smoke fixture; 1.2601% vs
  original FP32 activation reference. The fast batched, sequential and
  cached outputs agreed to 2e-5 tolerance, including split-file tests.
  Quantizing activations can change token selection; it is approximate.
- Original history, tokenizer, math and corrupt-file tests passed.
- Full-size synthetic zero-weight model (96,912,000 parameters), five-token
  prompt: sequential 231,679,788 logical bytes read; batched 54,404,908.
  This is 4.26x lower file-read traffic, not a 4.26x speed guarantee.
- Full-size tracked heap with 4 MiB cache: 16.20 MiB on desktop, versus
  about 11.9 MiB for the old engine. Actual device allocation may differ.
- Host SIGINT cancellation passed; ASan/UBSan smoke tests passed, with
  LeakSanitizer off for environment compatibility.
- Native preprocessor branch passes compile with a mock key header.
  Actual Ndless SDK compilation and hardware speed are NOT verified here.

A 396 MHz ARM processor and calculator storage are very limited for 97M weights.
Even after this change, first-token or per-token latency may still be long.
The trained model itself was unavailable for testing; only synthetic and random
fixtures were tested. The existing GitHub workflow additionally runs a tiny
PyTorch trained parity check when it succeeds. Full-model response quality and
runtime are still unknown. If RAM is insufficient, /cache 0 or a smaller cache
can reduce heap use after launch. Use the progress display to report which
layer or stage is slow, and keep a backup of the old executable.
