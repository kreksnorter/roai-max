# RoAI binary format v1

All integer fields and fp32 IEEE 754 values are little-endian.
The extensions .tns let the calculator transfer tools recognize the files;
the weights and tokenizer are raw RoAI assets, not TI documents.

## RTK1 tokenizer
- 4 bytes ASCII RTK1
- uint32 vocabulary size, uint32 number of merges
- For each ID, uint32 byte length followed by raw piece bytes
- For each merge in ascending creation rank, two uint32 IDs (left, right)
- Reserved IDs: 0 PAD, 1 BOS, 2 EOS, 3 USER, 4 ASSISTANT. They contain zero bytes.
- IDs 5..260 map each byte 0..255 exactly.
- Merge result ID = 261 + merge index.
- ASCII whitespace (tab–carriage return and space) is never joined to other
  bytes during training or encoding. At runtime, repeatedly merge the lowest
  available rank, breaking ties at the leftmost position.

## RME1 model
4-byte magic, then six uint32: vocabulary, width, layer count, attention
head count, context, FNV-1a 32-bit hash of exact tokenizer file. Header = 28 bytes.
No padding before tensors. Fixed deterministic tensor order:
1. Token embeddings (vocab x width).
2. Position embeddings (context x width).
3. For each block: RMS scale (width); Q, K, V, O matrices (each width x width);
   second RMS scale (width); MLP up (4*width x width); MLP down (width x 4*width).
4. Final RMS scale (width).
5. No separate output matrix: use token embedding rows as tied decoder.

Matrix rows are stored in groups of 64 columns. Each group is 36 bytes:
float32 scale, then 32 bytes each containing two signed 4-bit weights (low
nibble first). Quantization is symmetric [-7,7], scale = max(abs)/7 or 1 for
an all-zero block. Norm scale arrays are FP32. Native engine reads 32 KiB tiles,
uses float accumulation, and reads just the requested embedding/position rows.
No memory mapping or external accelerator is required.

## RMS1 split transfer manifest
The file named roai_model.tns is 16 bytes: RMS1 magic, uint32 total original
RME1 byte length, uint32 chunk length, uint32 chunk count. Files named
roai_model.00.tns, roai_model.01.tns, etc. are consecutive pieces of the original
RME1 bytes, not independent tensors. All except last must be exactly chunk length.
The native reader checks sizes and presents a virtual contiguous stream including
reads crossing boundaries. No joined duplicate file is created.

## RH01 history
Magic RH01, uint32 tokenizer hash, uint32 sequence length, then uint32 token IDs.
Maximum sequence = context; includes BOS, USER, ASSISTANT, EOS markers.
Format length and ID bounds are checked on load. No encryption.
