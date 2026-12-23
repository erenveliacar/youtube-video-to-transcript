#!/usr/bin/env python3
"""Web interface: paste YouTube links or drop your own files, pick a language, get transcripts.

Run:  python app.py   (opens http://127.0.0.1:8765 in your browser)
"""
import logging
import os
import platform
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

from flask import Flask, Response, abort, jsonify, render_template, request

import transcript as core

app = Flask(__name__)
app.config["PARALLEL"] = False  # experimental (--parallel): may a second video be transcribed at the same time?

jobs = {}          # job id -> job dict
order = []         # job ids in the order they were added
lock = threading.Lock()
changed = threading.Condition(lock)  # wakes the workers when a job moves on or is removed
work_queue = queue.Queue()

COPY_DIR = core.AUDIO_DIR / "copies"  # copies of dropped files: one folder per job, named after its id

PUBLIC_FIELDS = ("id", "url", "lang", "model", "translate", "timestamps", "status",
                 "progress", "title", "error", "language")


def _update(job_id, **fields):
    with lock:
        if job_id in jobs:
            jobs[job_id].update(fields)
            changed.notify_all()


def _fail(job_id, error):
    """Show the reason in the UI."""
    message = str(error).replace("ERROR: ", "").strip() or error.__class__.__name__
    _update(job_id, status="error", error=message, progress=None)


def _downloaded_job():
    """The next job whose audio waits for its transcription, or None. Call this with the lock held."""
    return next((jobs[i] for i in order if jobs[i]["status"] == "downloaded"), None)


def _running_jobs():
    """The jobs that are being transcribed. Call this with the lock held."""
    return [j for j in jobs.values() if j["status"] in ("loading", "transcribing")]


def _startable_job():
    """The next downloaded job if it may be transcribed now, or None. Call this with the lock held."""
    job, running = _downloaded_job(), _running_jobs()
    if not running:
        return job
    # A second one at the same time: only with --parallel, never on the CPU, and only with the same model, which
    # must be loaded already.
    if (job and app.config["PARALLEL"] and core.device_info()["device"] == "cuda" and len(running) == 1
            and running[0]["status"] == "transcribing" and running[0]["model"] == job["model"]):
        return job
    return None


def _take_job():
    """Wait until the next downloaded job may be transcribed, and mark it as started."""
    enough_memory_for = None
    while True:
        with lock:
            job = changed.wait_for(_startable_job)
            if not _running_jobs() or enough_memory_for == job["id"]:
                job["status"] = "loading"
                changed.notify_all()  # stage 1 may download the next video now
                return dict(job)
        # It would be the second one at the same time. Asking the GPU takes a moment, so the lock is not held.
        if core.free_gpu_memory() >= core.PARALLEL_FREE_MB[job["model"]]:
            enough_memory_for = job["id"]
        else:
            time.sleep(10)


def _stop_parallel(error):
    """Go back to one video at a time until the app is started again."""
    app.config["PARALLEL"] = False
    core.device_info()["note"] = ("Transcribing two videos at the same time was switched off after an error. "
                                  f"Videos are transcribed one at a time again. ({error})")
    print(f"Error, back to one video at a time: {error}", file=sys.stderr)


def _delete_audio(job):
    """Delete a job's downloaded audio, unless another job needs it. Call this with the lock held.

    The same video can be in the list twice (for example in two languages). Both jobs then use one file.
    The user's own files are never deleted.
    """
    if job.get("path"):
        return
    for other in jobs.values():
        if (other["id"] != job["id"]
                and other["status"] in ("downloading", "downloaded", "loading", "transcribing")
                and (other["url"] == job["url"] or other.get("audio") == job["audio"])):
            return
    Path(job["audio"]).unlink(missing_ok=True)


def _download_worker():
    """Stage 1: download the audio, one video at a time and at most one video ahead of stage 2."""
    while True:
        job_id = work_queue.get()
        with lock:
            changed.wait_for(lambda: not _downloaded_job())
            job = dict(jobs[job_id]) if job_id in jobs else None
            if not job or job["status"] != "queued":
                continue
            if job.get("path"):  # a file of the user, or the copy of a dropped one: nothing to download
                jobs[job_id].update(audio=job["path"], status="downloaded")
                changed.notify_all()
                continue
            jobs[job_id].update(status="downloading", progress=0)
        try:
            def on_download(stage, fraction):
                _update(job_id, status=stage, progress=fraction)

            audio, info = core.download(job["url"], on_progress=on_download)
            _update(job_id, title=info.get("title"), audio=str(audio), status="downloaded", progress=None)
        except Exception as e:  # keep the worker alive
            _fail(job_id, e)


def _transcribe_worker():
    """Stage 2: transcribe the downloaded audio, strictly one video at a time: the GPU is never shared.

    With the experimental --parallel there are two of these workers. See _startable_job for the conditions.
    """
    while True:
        job = _take_job()
        job_id = job["id"]
        parallel = app.config["PARALLEL"]
        try:
            core.get_model(job["model"], workers=2 if parallel else 1)
            _update(job_id, status="transcribing", progress=0)
            own_file = job.get("path")
            out, language = core.transcribe(
                job["audio"], job["lang"], job["model"], job["translate"], job["timestamps"],
                title=job.get("title"), source=None if own_file else job["url"],
                on_progress=lambda f: _update(job_id, progress=f), overwrite=not own_file,
                gpu_fallback=not parallel,
            )
            # The downloaded audio is only an intermediate file: remove it once the transcript exists.
            # The user's own files are never deleted, only the app's copy of a dropped file is.
            with lock:
                _delete_audio(job)
            _delete_copy(job_id)
            _update(job_id, status="done", progress=1, language=language, file=str(out))
        except Exception as e:  # keep the worker alive
            if parallel and isinstance(e, (RuntimeError, MemoryError)):  # for example out of memory
                _stop_parallel(e)
                _update(job_id, status="downloaded", progress=None)  # once more, but alone
            else:
                _fail(job_id, e)


def _public(job):
    return {k: job.get(k) for k in PUBLIC_FIELDS}


def _delete_copy(job_id):
    """Delete the app's copy of a dropped file, if this job has one. The original is never touched."""
    shutil.rmtree(COPY_DIR / job_id, ignore_errors=True)


def _add_job(options, lang, url, **fields):
    """Put one job in the queue. options: the model and the two checkboxes of the page."""
    job = {
        "id": uuid.uuid4().hex[:12],
        "url": url,
        "lang": lang if isinstance(lang, str) and lang in core.LANGUAGES else "auto",
        "model": options.get("model") if options.get("model") in core.MODELS else core.default_model(),
        "translate": bool(options.get("translate")),
        "timestamps": bool(options.get("timestamps")),
        "status": "queued",
        "progress": None,
        **fields,
    }
    with lock:
        jobs[job["id"]] = job
        order.append(job["id"])
    work_queue.put(job["id"])
    return _public(job)


def _from_own_page():
    """True if a request comes from this app's own page.

    Any website that is open in the browser can send requests to 127.0.0.1. It must not be able to
    make the app open files on this computer.
    """
    host = request.host.rsplit(":", 1)[0]
    return host in ("127.0.0.1", "localhost") and request.headers.get("Origin") in (
        None, f"http://{request.host}")


def _pasted_path(text):
    """Turn a pasted path into a Path: with quotes (Copy as path), as a file:// address, or with ~."""
    text = text.strip()
    if text[0] in "\"'" and text[0] == text[-1]:
        text = text[1:-1]
    if text.lower().startswith("file://"):
        text = url2pathname(urlsplit(text).path)
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{text} is not a full path on this computer.")
    return path


@app.get("/")
def index():
    # A list of [code, name] pairs, not a dict: tojson sorts dict keys, which would lose the order.
    return render_template("index.html", languages=list(core.LANGUAGES.items()), models=core.MODELS,
                           default_model=core.default_model(), extensions=core.MEDIA_EXTENSIONS)


@app.get("/api/jobs")
def list_jobs():
    with lock:
        return jsonify({
            "jobs": [_public(jobs[i]) for i in order if i in jobs],
            "device": {**{k: core.device_info()[k] for k in ("device", "name", "note")},
                       "parallel": app.config["PARALLEL"]},
        })


@app.post("/api/jobs")
def add_jobs():
    data = request.get_json(force=True) or {}
    created = []
    for item in data.get("items", []):
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip()
        if path:  # a file on this computer: read it in place, without a copy
            if not _from_own_page():
                abort(403)
            try:
                path = _pasted_path(path)
                core.check_media_file(path)
            except (OSError, ValueError, RuntimeError) as e:
                created.append({"error": str(e)})
                continue
            created.append(_add_job(data, item.get("lang"), str(path), path=str(path)))
            continue
        url = str(item.get("url", "")).strip()
        if not url.startswith(("http://", "https://")):
            continue
        created.append(_add_job(data, item.get("lang"), url))
    return jsonify({"jobs": created})


@app.post("/api/files")
def add_file():
    """Add one dropped file. The body of the request is the file, its name and options are in the address.

    A browser does not tell where a dropped file is, so the app has to work on a copy. The copy is
    deleted when its transcript is saved or its job is removed.
    """
    if not _from_own_page():
        abort(403)
    name = Path(request.args.get("name", "")).name
    job_id = uuid.uuid4().hex[:12]
    copy = COPY_DIR / job_id / name
    try:
        core.check_media_name(name)
        copy.parent.mkdir(parents=True)
        if (request.content_length or 0) > shutil.disk_usage(copy.parent).free:
            raise ValueError("There is not enough free disk space for a copy of this file. "
                             "Paste its full path instead: then the app reads it in place.")
        with open(copy, "wb") as f:
            shutil.copyfileobj(request.stream, f, 1024 * 1024)
        core.check_media_file(copy)
    except Exception as e:  # tell the page what is wrong, and leave no half copy behind
        _delete_copy(job_id)
        return jsonify(error=str(e)), 400
    return jsonify(job=_add_job(request.args, request.args.get("lang"), name, id=job_id, path=str(copy)))


@app.post("/api/jobs/<job_id>/retry")
def retry_job(job_id):
    with lock:
        job = jobs.get(job_id)
        if not job or job["status"] != "error":
            abort(400)
        job.update(status="queued", error=None, progress=None)
    work_queue.put(job_id)
    return jsonify(ok=True)


@app.delete("/api/jobs/<job_id>")
def remove_job(job_id):
    with lock:
        job = jobs.get(job_id)
        if job and job["status"] in ("queued", "downloaded", "done", "error"):
            del jobs[job_id]
            order.remove(job_id)
            changed.notify_all()
            _delete_copy(job_id)
            if job["status"] == "downloaded":  # downloaded ahead of time, but no longer wanted
                _delete_audio(job)
            return jsonify(ok=True)
    abort(400)


@app.get("/api/jobs/<job_id>/transcript")
def get_transcript(job_id):
    with lock:
        job = jobs.get(job_id)
        path = job.get("file") if job else None
    if not path:
        abort(404)
    text = open(path, encoding="utf-8").read()
    headers = {}
    if request.args.get("download"):
        from urllib.parse import quote
        headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(Path(path).name)}"
    return Response(text, mimetype="text/plain; charset=utf-8", headers=headers)


@app.post("/api/open-folder")
def open_folder():
    core.OUT_DIR.mkdir(parents=True, exist_ok=True)
    folder = str(core.OUT_DIR)
    system = platform.system()
    if system == "Darwin":
        subprocess.Popen(["open", folder])
    elif system == "Windows":
        subprocess.Popen(["explorer", folder])
    else:
        subprocess.Popen(["xdg-open", folder])
    return jsonify(ok=True)


APP_ID = "youtube-video-to-transcript"


@app.get("/api/app-id")
def app_id():
    return jsonify(app=APP_ID)


def _running_instance(preferred=8765):
    """Return the address of this app if it is already running, otherwise None."""
    import json
    import urllib.request

    for port in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                continue  # nothing is listening here
        url = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{url}/api/app-id", timeout=1) as r:
                if json.load(r).get("app") == APP_ID:
                    return url
        except Exception:
            pass  # another program uses this port
    return None


def _free_port(preferred=8765):
    for port in [preferred] + list(range(preferred + 1, preferred + 50)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return 0


def main():
    import argparse

    p = argparse.ArgumentParser(description="Start the web interface.")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.add_argument("--parallel", action="store_true",
                   default=os.environ.get("TRANSCRIPT_PARALLEL", "").lower() in ("on", "1", "2", "true", "yes"),
                   help="experimental: transcribe a second video at the same time if an NVIDIA GPU has enough free "
                        "memory (the same as TRANSCRIPT_PARALLEL=on)")
    args = p.parse_args()

    # Only one copy may run, so two transcriptions never share the GPU at the same time.
    existing = _running_instance(args.port)
    if existing:
        print(f"\n  YouTube Video to Transcript is already running at {existing}", flush=True)
        print("  Opening that page instead of starting a second copy.\n", flush=True)
        if not args.no_browser:
            webbrowser.open(existing)
        return

    # Copies that an earlier run left behind. Its list of jobs is gone, so nothing needs them any more.
    for folder in COPY_DIR.glob("[0-9a-f]" * 12):
        shutil.rmtree(folder, ignore_errors=True)

    dev = core.device_info()
    print(f"\n  Running on: {dev['name']}", flush=True)
    if dev["note"]:
        print(f"  Note: {dev['note']}", flush=True)
    if args.parallel:
        app.config["PARALLEL"] = dev["device"] == "cuda"
        print("  Experimental: two videos at the same time when the GPU has enough free memory."
              if app.config["PARALLEL"] else
              "  Note: two videos at the same time need an NVIDIA GPU, so it is one at a time.", flush=True)
    threading.Thread(target=_download_worker, daemon=True).start()
    for _ in range(2 if app.config["PARALLEL"] else 1):
        threading.Thread(target=_transcribe_worker, daemon=True).start()
    port = _free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    import flask.cli
    flask.cli.show_server_banner = lambda *a, **k: None
    print(f"\n  YouTube Video to Transcript is running at {url}", flush=True)
    print("  Keep this window open. Press Ctrl+C to stop.\n", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=[url]).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
