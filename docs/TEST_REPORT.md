# Verification report

Environment: Linux x86 host, GCC, Python 3.12 and NumPy. 2026-12-29.
This is a source delivery with an untrained tiny fixture.

## Passed locally

- Portable C engine compiled with -O3 -std=c99 -Wall -Wextra -Werror.
- Python modules passed compileall syntax checking.
- Seed generation and held-out split: 395 training, 43 validation records.
  Smoke tokenizer successfully learned exactly 320 entries.
- Native/Python token IDs agreed on English, Turkish, unfamiliar emoji and
  whitespace strings. UTF-8 byte roundtrip was exact.
- Quantized native logits matched the NumPy reference with INT4 weights and
  INT8 KV cache at 1, 3 and full prompt lengths. Maximum absolute error:
  0.00000036 on the deterministic 123,200-parameter random fixture.
- Used native generation with greedy sampling, numeric sqrt and precedence
  checks, rejection of invalid division, inert RoIO state, history save/reload
  and clear. Corrupt/truncated model and mismatched tokenizer rejected.
- Split transfer files (including reads crossing chunk boundaries) gave
  identical logits; missing chunk rejected.
- Ran a full 28,000-vocabulary, 96,912,000-parameter synthetic zero-weight
  model through the actual file-streaming engine for one output position:
  54,585,628 bytes; 28,000 zero logits as expected; tracked heap 11.90 MiB.
  This validates sizing and streaming, NOT language quality or calculator speed.
- Host SIGINT aborted a full-size prefill and returned to prompt.
- AddressSanitizer and UndefinedBehaviorSanitizer passed the portable smoke
  tests with leak detection disabled because LeakSanitizer cannot run under
  the environment's ptrace restriction.
- Native preprocessor branch compiled against a mock key header to catch
  ordinary C syntax/warnings. This is **not** compilation with the Ndless SDK.
- GitHub Actions YAML parsed and expected jobs were present.
- Exported a random smoke model and matching tokenizer included in the ZIP.

## Not verified here

- PyTorch was not installed in this environment; no actual training,
  validation perplexity, checkpoint loading, DirectML operator training, or
  trained model export was executed locally. A short CPU training/export and
  PyTorch-to-native parity test is provided in GitHub Actions; run the workflow.
- Actual Ndless cross-compilation, SDK/console-link behavior, generated .tns
  executable and OS 6.2 hardware execution. No precompiled executable included.
- TI transfer utility's max file size, actual free device RAM/flash, file
  access throughput, generation tokens/sec, keyboard and on-device ESC
  behavior. No five-minute answer guarantee.
- RX 7600 DirectML driver, VRAM headroom, PowerShell execution and Windows GPU
  training speed. DirectML is experimental; follow the CPU fallback.
- The math server Lua companion is written for the documented math.evalStr API
  but hasn't been run on TI software/hardware. Result transfer is manual.
- RoIO is future work, intentionally not connected to hardware.
- No language quality, instruction-following or safety alignment claim: the
  test fixture is random, and even a trained 100M model is limited.

The model has not been trained; the user's own suitable corpus and training
time are required. Review the README before spending time on the full model.
