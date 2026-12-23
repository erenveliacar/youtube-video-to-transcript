#!/usr/bin/env python3
"""Is whisper.cpp on the Apple GPU faster than the usual engine (faster-whisper on the CPU) on this Mac?

Install whisper.cpp first:  brew install whisper-cpp

Usage (take an audio or video file of about 5 to 10 minutes):
  python benchmark_mac.py FILE --model small

Each engine is timed twice, in the order CPU, GPU, GPU, CPU, so that a Mac that gets warm and slows down
does not favor one of them. The transcripts are thrown away and your file is not changed.
"""
import argparse
import difflib
import os
import sys
import tempfile
import time
from pathlib import Path

import transcript as core


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--model", choices=core.MODELS, default="small", help="Whisper model (default: small)")
    p.add_argument("--lang", type=core._language_code, default="auto", metavar="CODE",
                   help="spoken language code (default: auto)")
    args = p.parse_args()
    if not Path(args.file).is_file():
        p.error(f"file not found: {args.file}")

    os.environ["TRANSCRIPT_ENGINE"] = "whisper.cpp"
    gpu = core.device_info()
    if gpu["device"] != "metal":
        sys.exit(f"The Apple GPU can't be used. {gpu['note'] or ''}")
    cpu = {"device": "cpu", "compute_type": "int8", "name": "CPU", "note": None}
    print(f"Loading model '{args.model}' (the first run downloads it once for each engine)...")
    for device in (cpu, gpu):
        core._device = device
        core.get_model(args.model)

    seconds, words = {"cpu": [], "metal": []}, {}
    for device in (cpu, gpu, gpu, cpu):
        core._device = device
        with tempfile.TemporaryDirectory() as folder:
            start = time.perf_counter()
            out, _ = core.transcribe(args.file, args.lang, args.model, out_dir=folder)
            took = time.perf_counter() - start
            text = out.read_text(encoding="utf-8")
        if core.device_info() is not device:  # whisper.cpp failed and the CPU took over
            sys.exit(core.device_info()["note"])
        engine = "whisper.cpp on the Apple GPU" if device is gpu else "faster-whisper on the CPU"
        print(f"  {engine + ':':30}{took:7.1f} s")
        seconds[device["device"]].append(took)
        words[device["device"]] = text.split("-" * 40)[1].split()

    change = sum(seconds["metal"]) / sum(seconds["cpu"]) - 1
    same = difflib.SequenceMatcher(None, words["cpu"], words["metal"], autojunk=False).ratio()
    print(f"The Apple GPU took {abs(change):.0%} {'less' if change < 0 else 'more'} time than the CPU.")
    print(f"The words of the two transcripts are {same:.0%} the same.")


if __name__ == "__main__":
    main()
