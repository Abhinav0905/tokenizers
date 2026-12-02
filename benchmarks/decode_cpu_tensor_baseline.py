"""Measure CPU token ID conversion for issue #2793 without a GPU or model.

Pass the GPT-2 tokenizer JSON from the repository's test fixture revision.
This compares existing input paths only. It does not implement DLPack import
or measure pinned memory, CUDA events, or end-to-end generation latency.
"""

import argparse
import platform
from statistics import median
from timeit import Timer

import tokenizers
import torch
from tokenizers.decoders import DecodeStream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_json")
    parser.add_argument("--iterations", type=int, default=400)
    args = parser.parse_args()
    tokenizer = tokenizers.Tokenizer.from_file(args.tokenizer_json).compile()
    ids = tokenizer.encode("Hello, streaming 世界! " * 80).ids[:256]
    assert len(ids) == 256

    def measure(callback, chunks):
        timer = Timer(callback)
        timer.timeit(20)
        elapsed = median(timer.repeat(repeat=7, number=args.iterations))
        return elapsed * 1e6 / (args.iterations * chunks)

    print(f"Python {platform.python_version()}, {platform.platform()}")
    print(f"Tokenizers {tokenizers.__version__}, PyTorch {torch.__version__}, CPU int64")
    print("IDs/chunk | .tolist() | stream(list) | stream(.tolist()) | decode(list) | decode(.tolist())")
    print("Median microseconds per chunk; tensor creation is outside the timer.")
    for width in (1, 8, 32):
        lists = [ids[i : i + width] for i in range(0, len(ids), width)]
        tensors = [torch.tensor(chunk, dtype=torch.int64) for chunk in lists]

        def stream(chunks):
            decoder = DecodeStream()
            return "".join(decoder.step(tokenizer, chunk) or "" for chunk in chunks)

        def decode(chunks):
            return [tokenizer.decode(chunk) for chunk in chunks]

        assert stream(lists) == stream(t.tolist() for t in tensors) == tokenizer.decode(ids)
        assert decode(lists) == decode(t.tolist() for t in tensors)
        callbacks = (
            lambda: [tensor.tolist() for tensor in tensors],
            lambda: stream(lists),
            lambda: stream(tensor.tolist() for tensor in tensors),
            lambda: decode(lists),
            lambda: decode(tensor.tolist() for tensor in tensors),
        )
        timing = [f"{measure(fn, len(lists)):.3f}" for fn in callbacks]
        print(" | ".join((str(width), *timing)))
        if width == 1:
            assert stream(tensor.item() for tensor in tensors) == tokenizer.decode(ids)
            scalar_time = measure(lambda: stream(tensor.item() for tensor in tensors), len(lists))
            print(f"1 ID/chunk, stream(.item()): {scalar_time:.3f} µs")


if __name__ == "__main__":
    main()
