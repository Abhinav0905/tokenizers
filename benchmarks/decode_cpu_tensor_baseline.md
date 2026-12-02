# CPU token ID conversion baseline for #2793

This measures the current Python paths for [Tokenizers #2793](https://github.com/huggingface/tokenizers/issues/2793). It does not implement DLPack input. It excludes tensor creation, GPU copies, synchronization and model inference.

```sh
python -m pip install tokenizers==1.0.0rc5 torch==2.15.0
curl -fL -o gpt2.json https://huggingface.co/datasets/hf-internal-testing/tokenizers-test-data/resolve/8ab6a610963aa5b507de793e56a2a1ab0a5b4110/gpt2.json
python benchmarks/decode_cpu_tensor_baseline.py gpt2.json
```

Fixture SHA-256: `8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6`.

Apple M4, macOS 26.6.2 arm64, CPython 3.12.14. The script checks that the input paths produce the same text before timing. These are medians of three process runs, each of which reports a median of seven batches of 400 repetitions, in microseconds per chunk.

| IDs/chunk | `.tolist()` only | Stream with list | Stream with `.tolist()` | Decode with list | Decode with `.tolist()` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.102 | 0.570 | 0.681 | 0.158 | 0.272 |
| 8 | 0.138 | 0.750 | 0.924 | 0.268 | 0.429 |
| 32 | 0.263 | 1.255 | 1.559 | 0.543 | 0.838 |

Passing a Python scalar from `.item()` to `DecodeStream.step` took 0.231 µs per one-ID chunk and produced the same text on this trace. It exercises the single-ID path without building a list. These CPU results do not establish the latency of a CUDA pinned-memory ring or the expected gain from DLPack import.
