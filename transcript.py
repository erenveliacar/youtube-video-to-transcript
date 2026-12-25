#!/usr/bin/env python3
"""Download YouTube audio and transcribe it locally with Whisper.

Usage:
  python transcript.py run URL [URL ...] --lang tr
  python transcript.py download URL [URL ...]
  python transcript.py transcribe FILE [FILE ...] --lang en   (mp3, m4a, wav, webm, mp4, ...)

Uses an NVIDIA GPU automatically when one is available (set TRANSCRIPT_DEVICE=cpu to force the CPU).
Experimental: TRANSCRIPT_ENGINE=whisper.cpp uses the GPU of a Mac with Apple Silicon (see README.md).
Tip: run `python app.py` for the web interface.
"""
import argparse
import ctypes
import ctypes.util
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR / "audio"
OUT_DIR = BASE_DIR / "transcripts"

# Every language Whisper supports (faster_whisper.tokenizer._LANGUAGE_CODES), with its English name.
# Order: Auto-detect, Turkish and English first, then the rest by name. The web page keeps this order.
LANGUAGES = {
    "auto": "Auto-detect", "tr": "Turkish", "en": "English",
    "af": "Afrikaans", "sq": "Albanian", "am": "Amharic", "ar": "Arabic", "hy": "Armenian",
    "as": "Assamese", "az": "Azerbaijani", "ba": "Bashkir", "eu": "Basque", "be": "Belarusian",
    "bn": "Bengali", "bs": "Bosnian", "br": "Breton", "bg": "Bulgarian", "my": "Burmese",
    "yue": "Cantonese", "ca": "Catalan", "zh": "Chinese", "hr": "Croatian", "cs": "Czech",
    "da": "Danish", "nl": "Dutch", "et": "Estonian", "fo": "Faroese", "fi": "Finnish",
    "fr": "French", "gl": "Galician", "ka": "Georgian", "de": "German", "el": "Greek",
    "gu": "Gujarati", "ht": "Haitian Creole", "ha": "Hausa", "haw": "Hawaiian", "he": "Hebrew",
    "hi": "Hindi", "hu": "Hungarian", "is": "Icelandic", "id": "Indonesian", "it": "Italian",
    "ja": "Japanese", "jw": "Javanese", "kn": "Kannada", "kk": "Kazakh", "km": "Khmer",
    "ko": "Korean", "lo": "Lao", "la": "Latin", "lv": "Latvian", "ln": "Lingala",
    "lt": "Lithuanian", "lb": "Luxembourgish", "mk": "Macedonian", "mg": "Malagasy", "ms": "Malay",
    "ml": "Malayalam", "mt": "Maltese", "mi": "Maori", "mr": "Marathi", "mn": "Mongolian",
    "ne": "Nepali", "no": "Norwegian", "nn": "Norwegian Nynorsk", "oc": "Occitan", "ps": "Pashto",
    "fa": "Persian", "pl": "Polish", "pt": "Portuguese", "pa": "Punjabi", "ro": "Romanian",
    "ru": "Russian", "sa": "Sanskrit", "sr": "Serbian", "sn": "Shona", "sd": "Sindhi",
    "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian", "so": "Somali", "es": "Spanish",
    "su": "Sundanese", "sw": "Swahili", "sv": "Swedish", "tl": "Tagalog", "tg": "Tajik",
    "ta": "Tamil", "tt": "Tatar", "te": "Telugu", "th": "Thai", "bo": "Tibetan", "tk": "Turkmen",
    "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese", "cy": "Welsh",
    "yi": "Yiddish", "yo": "Yoruba",
}
MODELS = ["tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"]
# Audio and video files the web page accepts. The command line tries any file.
MEDIA_EXTENSIONS = [
    ".mp3", ".m4a", ".m4b", ".aac", ".wav", ".flac", ".ogg", ".oga", ".opus", ".wma", ".aif", ".aiff",
    ".caf", ".amr", ".mka", ".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".wmv", ".flv", ".mpg",
    ".mpeg", ".ts", ".mts", ".m2ts", ".3gp", ".ogv",
]
GPU_BATCH_SIZE = 8
# Experimental, off by default (app.py --parallel): the free video memory in MB that the GPU must report before
# a second transcription starts next to a running one. It must be enough for the work of both, because the first
# one may only have loaded the model so far. These are the amounts that the original Whisper project lists for a
# whole separate run of each model. Here both share one loaded model, so there should be some reserve. They have
# not been checked with a real GPU yet.
PARALLEL_FREE_MB = {"tiny": 1000, "base": 1000, "small": 2000, "medium": 5000,
                    "large-v3-turbo": 6000, "large-v3": 10000}

_models = {}
_device = None


class NotAVideoError(ValueError):
    """Raised when a link points to a playlist or channel instead of one video."""


# ---------------------------------------------------------------- device (CPU / NVIDIA GPU)

def _load_cuda_libraries():
    """Make the pip-installed NVIDIA libraries (requirements-gpu.txt) loadable. Returns True on success.

    Linux needs only cuBLAS. Windows also needs cuDNN: the Windows build of the Whisper engine ships
    only cuDNN's small loader, which looks for the rest (cudnn_ops64_9.dll, ...) on the PATH.
    """
    paths = sysconfig.get_paths()
    site_dirs = {paths["purelib"], paths["platlib"]}
    if sys.platform == "win32":
        found = False
        for base in site_dirs:
            for lib in ("cublas", "cudnn"):
                lib_dir = Path(base) / "nvidia" / lib / "bin"
                if not lib_dir.is_dir():
                    continue
                os.add_dll_directory(str(lib_dir))
                os.environ["PATH"] = str(lib_dir) + os.pathsep + os.environ.get("PATH", "")
                if lib == "cublas":
                    try:
                        for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
                            if (lib_dir / name).exists():
                                ctypes.CDLL(str(lib_dir / name))
                        found = True
                    except OSError:
                        return False
        return found
    for base in site_dirs:
        lib_dir = Path(base) / "nvidia" / "cublas" / "lib"
        if not lib_dir.is_dir():
            continue
        try:
            for name in ("libcublasLt.so.12", "libcublas.so.12"):
                if (lib_dir / name).exists():
                    ctypes.CDLL(str(lib_dir / name), mode=ctypes.RTLD_GLOBAL)
            return True
        except OSError:
            return False
    # Not installed with pip: it may still be installed system-wide (CUDA toolkit).
    return ctypes.util.find_library("cublas") is not None


def _whisper_cpp():
    """The path of whisper.cpp's program, or None. It is the experimental engine for the Apple GPU."""
    return shutil.which("whisper-cli", path=os.environ.get("PATH", "") + os.pathsep + "/opt/homebrew/bin")


def _gpu_name():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0] or None
    except Exception:
        return None


def free_gpu_memory():
    """Free video memory in MB, or 0 if it is unknown. With several GPUs, that of the fullest one."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return min(int(number) for number in out.stdout.split())
    except Exception:
        return 0


def device_info():
    """Pick the device once: an NVIDIA GPU if usable, otherwise the CPU."""
    global _device
    if _device:
        return _device
    _device = {"device": "cpu", "compute_type": "int8", "name": "CPU", "note": None}
    if os.environ.get("TRANSCRIPT_DEVICE", "auto").lower() == "cpu":
        return _device
    if os.environ.get("TRANSCRIPT_ENGINE"):  # experimental, off by default
        if (os.environ["TRANSCRIPT_ENGINE"].lower() != "whisper.cpp"
                or sys.platform != "darwin" or platform.machine() != "arm64"):
            _device["note"] = ("TRANSCRIPT_ENGINE is ignored. It can only be whisper.cpp, "
                               "and only on a Mac with Apple Silicon (M1 or newer).")
        elif _whisper_cpp():
            _device = {"device": "metal", "compute_type": None, "name": "Apple GPU (experimental)", "note": None}
            return _device
        else:
            _device["note"] = ("whisper.cpp is not installed, so the CPU is used. "
                               "Install it with: brew install whisper-cpp")
    try:
        import ctranslate2
        gpus = ctranslate2.get_cuda_device_count()
    except Exception:
        gpus = 0
    if gpus > 0:
        if _load_cuda_libraries():
            _device = {"device": "cuda", "compute_type": "float16",
                       "name": _gpu_name() or "NVIDIA GPU", "note": _device["note"]}
        else:
            _device["note"] = ("An NVIDIA GPU was found but its libraries are missing, so the CPU is used. "
                               "Install them with: pip install -r requirements-gpu.txt")
    return _device


def default_model():
    return "large-v3" if device_info()["device"] == "cuda" else "small"


def _use_cpu_instead(error):
    global _device
    _device = {"device": "cpu", "compute_type": "int8", "name": "CPU",
               "note": f"The GPU could not be used, so the CPU is used instead. ({error})"}
    print(f"GPU failed, using CPU: {error}", file=sys.stderr)


def get_model(name=None, workers=1):
    """Load a Whisper model once and reuse it. The first use downloads it.

    workers=2 loads it for two transcriptions at the same time (only on a GPU).
    """
    from faster_whisper import WhisperModel

    name = name or default_model()
    dev = device_info()
    key = (name, dev["device"])
    if dev["device"] == "metal" and key not in _models:  # whisper.cpp loads the model itself, it needs the file
        from huggingface_hub import hf_hub_download
        _models[key] = hf_hub_download("ggerganov/whisper.cpp", f"ggml-{name}.bin")
    if key not in _models:
        try:
            _models[key] = WhisperModel(name, device=dev["device"], compute_type=dev["compute_type"],
                                        num_workers=workers if dev["device"] == "cuda" else 1)
        except RuntimeError as e:
            if dev["device"] != "cuda":
                raise
            _use_cpu_instead(e)
            return get_model(name)
    return _models[key]


# ---------------------------------------------------------------- download

def download(url, audio_dir=AUDIO_DIR, on_progress=None):
    """Download one video's audio in the original format YouTube serves (usually Opus in .webm).

    The audio is not converted: re-encoding adds a small quality loss and gives Whisper nothing.
    on_progress(stage, fraction) is called with stage "downloading".
    Returns (audio_path, info_dict).
    """
    from yt_dlp import YoutubeDL

    audio_dir = Path(audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)

    def progress_hook(d):
        if on_progress and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if total:
                on_progress("downloading", min(d.get("downloaded_bytes", 0) / total, 1.0))

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(audio_dir / "%(title).80s [%(id)s].%(ext)s"),
        "noplaylist": True,
        # Playlists/channels are only listed, never downloaded (see check below).
        "extract_flat": "in_playlist",
        "progress_hooks": [progress_hook],
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info.get("_type") in ("playlist", "multi_video"):
            raise NotAVideoError(
                "This link is a playlist or channel. Paste links to individual videos."
            )
        downloads = info.get("requested_downloads") or []
        if downloads and downloads[-1].get("filepath"):
            path = Path(downloads[-1]["filepath"])
        else:
            path = Path(ydl.prepare_filename(info))
    return path, info


# ---------------------------------------------------------------- your own files

def check_media_name(name):
    """Raise ValueError if a file name does not look like audio or video."""
    if Path(name).suffix.lower() not in MEDIA_EXTENSIONS:
        raise ValueError(f"{Path(name).name} is not an audio or video file the app can use. "
                         "Try mp3, m4a, wav, flac, ogg, mp4, mov, mkv or webm.")


def check_media_file(path):
    """Raise ValueError with a clear reason if a file on this computer can't be transcribed."""
    import av

    path = Path(path)
    if path.is_dir():
        raise ValueError(f"{path} is a folder. Add the audio or video files inside it.")
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    check_media_name(path.name)
    if path.stat().st_size == 0:
        raise ValueError(f"{path.name} is empty.")
    try:
        with av.open(str(path), metadata_errors="ignore") as media:
            has_sound = len(media.streams.audio) > 0
    except av.FFmpegError:
        raise ValueError(f"{path.name} can't be read. It may be damaged, or not really a "
                         f"{path.suffix.lower()} file.") from None
    if not has_sound:
        raise ValueError(f"{path.name} has no sound, so there is nothing to transcribe.")


# ---------------------------------------------------------------- transcribe

def _timestamp(seconds):
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _save_speech(audio_path, wav_path):
    """Save the parts with speech as a WAV file that whisper.cpp can read. The usual engine skips silence as well.

    Returns a function that turns a time in the WAV file into the time in the original, or None without speech.
    """
    import numpy as np
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import SpeechTimestampsMap, collect_chunks, get_speech_timestamps

    audio = decode_audio(str(audio_path))
    speech = get_speech_timestamps(audio)
    samples = np.concatenate(collect_chunks(audio, speech)[0])
    with wave.open(str(wav_path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", None))
        f.writeframes((samples * 32768).astype("<i2").tobytes())
    return SpeechTimestampsMap(speech, 16000).get_original_time if speech else None


def _run_whisper_cpp(audio_path, model_file, lang, task, timestamps, on_progress):
    """Like _run_whisper, but with whisper.cpp on the Apple GPU. Raises RuntimeError if whisper.cpp fails.

    whisper.cpp runs as a separate program, so this one goes on even if it crashes.
    """
    with tempfile.TemporaryDirectory() as folder:
        wav, result = Path(folder) / "speech.wav", Path(folder) / "speech.wav.json"
        original_time = _save_speech(audio_path, wav)
        if not original_time:
            return [], SimpleNamespace(language="unknown" if lang == "auto" else lang)
        command = [_whisper_cpp(), "--model", model_file, "--file", str(wav), "--language", lang,
                   "--output-json", "--print-progress", "--suppress-nst"]
        if task == "translate":
            command.append("--translate")
        message = ""
        with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              encoding="utf-8", errors="replace") as program:
            for line in program.stderr:
                message = line.strip() or message
                progress = re.search(r"progress = *(\d+)%", line)
                if progress and on_progress:
                    on_progress(min(int(progress[1]) / 100, 1.0))  # the last step can be above 100%
                if "no GPU found" in line:  # it would go on with the CPU, but there the usual engine is better
                    program.kill()
                    break
        if program.returncode or not result.exists():
            raise RuntimeError(f"whisper.cpp stopped with code {program.returncode}: {message}")
        data = json.loads(result.read_text(encoding="utf-8", errors="replace"), strict=False)

    lines = []
    for seg in data["transcription"]:
        text = seg["text"].strip()
        if text:
            start = original_time(seg["offsets"]["from"] / 1000)
            lines.append(f"[{_timestamp(start)}] {text}" if timestamps else text)
    return lines, SimpleNamespace(language=data["result"]["language"])


def _run_whisper(audio_path, model_name, lang, task, timestamps, batched, on_progress):
    model = get_model(model_name)
    if device_info()["device"] == "metal":
        try:
            return _run_whisper_cpp(audio_path, model, lang, task, timestamps, on_progress)
        except RuntimeError as e:
            _use_cpu_instead(e)
            model = get_model(model_name)
    language = None if lang == "auto" else lang
    if batched:
        from faster_whisper import BatchedInferencePipeline

        segments, info = BatchedInferencePipeline(model=model).transcribe(
            str(audio_path), language=language, task=task, batch_size=GPU_BATCH_SIZE,
            without_timestamps=False)
    else:
        segments, info = model.transcribe(str(audio_path), language=language, task=task,
                                          vad_filter=True)
    lines = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        lines.append(f"[{_timestamp(seg.start)}] {text}" if timestamps else text)
        if on_progress and info.duration:
            on_progress(min(seg.end / info.duration, 1.0))
    return lines, info


def transcribe(audio_path, lang="auto", model_name=None, translate=False,
               timestamps=False, out_dir=OUT_DIR, title=None, source=None, on_progress=None,
               overwrite=True, gpu_fallback=True):
    """Transcribe one audio file to a .txt file.

    on_progress(fraction) is called as transcription advances.
    overwrite=False keeps an existing transcript with the same name and adds a number to the new one.
    gpu_fallback=False raises GPU errors instead of trying again without batching or on the CPU.
    Returns (txt_path, detected_language).
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"File not found: {audio_path}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = model_name or default_model()
    if lang == "yue" and model_name not in ("large-v3", "large-v3-turbo"):
        # Cantonese came with large-v3: the smaller models have no language token for it.
        raise ValueError("Cantonese needs the large-v3 or large-v3-turbo model.")
    task = "translate" if translate else "transcribe"

    on_gpu = device_info()["device"] == "cuda"
    try:
        # On a GPU, several pieces of audio are processed at once (much faster).
        lines, info = _run_whisper(audio_path, model_name, lang, task, timestamps, on_gpu, on_progress)
    except RuntimeError as e:
        if not on_gpu or not gpu_fallback:
            raise
        if "out of memory" in str(e).lower():
            print("GPU memory is full, retrying without batching...", file=sys.stderr)
        else:
            _use_cpu_instead(e)
        lines, info = _run_whisper(audio_path, model_name, lang, task, timestamps, False, on_progress)

    header = [
        f"Title: {title or audio_path.stem}",
        f"Source: {source or audio_path.name}",
        f"Language: {info.language}" + (" (translated to English)" if translate else ""),
        f"Model: {model_name}",
        f"Date: {dt.date.today().isoformat()}",
        "-" * 40,
        "",
    ]
    out = out_dir / (audio_path.stem + ".txt")
    number = 2
    while True:
        try:
            # "x" fails if the file exists, also when another transcription has created it just now.
            with open(out, "w" if overwrite else "x", encoding="utf-8") as f:
                f.write("\n".join(header + lines) + "\n")
            return out, info.language
        except FileExistsError:
            out = out_dir / f"{audio_path.stem} ({number}).txt"
            number += 1


# ---------------------------------------------------------------- command line

def _print_progress(fraction):
    print(f"\r  {fraction:.0%}", end="", flush=True)


def _cli_download(urls):
    files = []
    for url in urls:
        print(f"Downloading: {url}")
        try:
            path, info = download(url)
        except Exception as e:  # keep going with the other links
            print(f"  FAILED: {e}", file=sys.stderr)
            continue
        print(f"  Saved: {path}")
        files.append((path, info.get("title"), url))
    return files


def _cli_transcribe(items, args, delete_audio=False):
    dev = device_info()
    if dev["note"]:
        print(f"Note: {dev['note']}")
    model = args.model or default_model()
    print(f"Running on: {dev['name']}")
    print(f"Loading model '{model}' (the first run downloads it)...")
    get_model(model)
    for path, title, source in items:
        print(f"Transcribing: {Path(path).name}")
        try:
            out, language = transcribe(path, args.lang, model, args.translate,
                                       args.timestamps, title=title, source=source,
                                       on_progress=_print_progress)
        except Exception as e:
            print(f"\n  FAILED: {e}", file=sys.stderr)
            continue
        print(f"\n  Saved: {out} (language: {language})")
        if delete_audio:  # only for audio this program downloaded, never the user's own files
            Path(path).unlink(missing_ok=True)


def _language_code(value):
    """argparse type for --lang: a short error instead of printing every valid code."""
    code = value.strip().lower()
    if code not in LANGUAGES:
        raise argparse.ArgumentTypeError(
            f"unknown language code '{value}'. Examples: tr, en, de. "
            "Use auto to detect it. See 'Supported languages' in the README for all codes.")
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_options(sp):
        sp.add_argument("--lang", type=_language_code, default="auto", metavar="CODE",
                        help="spoken language code, for example tr, en or de, or auto (default: auto); "
                             "all codes are listed in the README")
        sp.add_argument("--model", choices=MODELS, default=None,
                        help="Whisper model (default: large-v3 on an NVIDIA GPU, small on CPU)")
        sp.add_argument("--translate", action="store_true",
                        help="translate the speech into English")
        sp.add_argument("--timestamps", action="store_true",
                        help="add [hh:mm:ss] before each line")

    sp = sub.add_parser("run", help="download, transcribe, then delete the downloaded audio")
    sp.add_argument("urls", nargs="+")
    add_options(sp)
    sp = sub.add_parser("download", help="only download the audio")
    sp.add_argument("urls", nargs="+")
    sp = sub.add_parser("transcribe", help="only transcribe audio files")
    sp.add_argument("files", nargs="+")
    add_options(sp)

    args = p.parse_args()
    if args.cmd == "download":
        _cli_download(args.urls)
    elif args.cmd == "transcribe":
        _cli_transcribe([(f, None, None) for f in args.files], args)
    else:
        items = _cli_download(args.urls)
        if items:
            _cli_transcribe(items, args, delete_audio=True)


if __name__ == "__main__":
    main()
