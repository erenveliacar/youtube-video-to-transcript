#!/usr/bin/env python3
"""Is transcribing two files at the same time faster than one after the other on your NVIDIA GPU?

Usage (take 4 or more files of similar length, each at least a few minutes long):
  python benchmark_parallel.py FILE FILE [FILE ...] --model small

Both ways are timed twice, in the order one, two, two, one, so that a GPU that gets warm and slows down
does not favor one of them. The transcripts are thrown away and your files are not changed.
"""
import argparse
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import transcript as core


def measure(files, at_once, args):
    """Transcribe all files. Returns the seconds it took, the least free video memory in MB, and the texts."""
    free, finished = [core.free_gpu_memory()], threading.Event()

    def watch_memory():
        while not finished.wait(0.5):
            free.append(core.free_gpu_memory())

    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(at_once) as pool:
        def transcribe(number):
            out, _ = core.transcribe(files[number], args.lang, args.model, gpu_fallback=False,
                                     out_dir=Path(folder) / str(number))
            return out.read_text(encoding="utf-8")

        threading.Thread(target=watch_memory, daemon=True).start()
        start = time.perf_counter()
        try:
            texts = list(pool.map(transcribe, range(len(files))))
        finally:
            finished.set()
        return time.perf_counter() - start, min(free), texts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--model", choices=core.MODELS, default="small", help="Whisper model (default: small)")
    p.add_argument("--lang", type=core._language_code, default="auto", metavar="CODE",
                   help="spoken language code (default: auto)")
    args = p.parse_args()
    if len(args.files) < 2:
        p.error("at least 2 files are needed")
    for file in args.files:
        if not Path(file).is_file():
            p.error(f"file not found: {file}")

    if core.device_info()["device"] == "cuda":
        print(f"Loading model '{args.model}' (the first run downloads it)...")
        model = core.get_model(args.model, workers=2)
    if core.device_info()["device"] != "cuda":
        sys.exit(f"This needs an NVIDIA GPU that the app can use. {core.device_info()['note'] or ''}")
    import numpy as np
    list(model.transcribe(np.zeros(30 * 16000, dtype="float32"), language="en")[0])  # warm up, not timed

    print(f"{core.device_info()['name']}, model {args.model}, {len(args.files)} files")
    runs = {1: [], 2: []}
    for at_once in (1, 2, 2, 1):
        try:
            seconds, free, texts = measure(args.files, at_once, args)
        except (RuntimeError, MemoryError) as e:
            sys.exit(f"  {at_once} at a time failed: {e}")
        runs[at_once].append((seconds, free, texts))
        print(f"  {at_once} at a time: {seconds:7.1f} s, least free video memory: {free} MB")

    one, two = (sum(run[0] for run in runs[n]) / 2 for n in (1, 2))
    memory = min(run[1] for run in runs[1]) - min(run[1] for run in runs[2])
    same = all(run[2] == runs[1][0][2] for run in runs[1] + runs[2])
    print(f"Two at a time took {abs(1 - two / one):.0%} {'less' if two < one else 'more'} time than one at a time.")
    print(f"The second transcription needed about {memory} MB more video memory. "
          f"The app starts one only if {core.PARALLEL_FREE_MB[args.model]} MB are free.")
    print(f"All runs gave the same transcripts: {'yes' if same else 'no'}")


if __name__ == "__main__":
    main()
