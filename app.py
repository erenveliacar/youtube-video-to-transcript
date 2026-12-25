#!/usr/bin/env python3
"""Web interface: paste YouTube links, pick a language, get transcripts.

Run:  python app.py   (opens http://127.0.0.1:8765 in your browser)
"""
import logging
import platform
import queue
import socket
import subprocess
import threading
import uuid
import webbrowser
from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request

import transcript as core

app = Flask(__name__)

jobs = {}          # job id -> job dict
order = []         # job ids in the order they were added
lock = threading.Lock()
changed = threading.Condition(lock)  # wakes the workers when a job moves on or is removed
work_queue = queue.Queue()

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


def _delete_audio(job):
    """Delete a job's downloaded audio, unless another job needs it. Call this with the lock held.

    The same video can be in the list twice (for example in two languages). Both jobs then use one file.
    """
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
            jobs[job_id].update(status="downloading", progress=0)
        try:
            def on_download(stage, fraction):
                _update(job_id, status=stage, progress=fraction)

            audio, info = core.download(job["url"], on_progress=on_download)
            _update(job_id, title=info.get("title"), audio=str(audio), status="downloaded", progress=None)
        except Exception as e:  # keep the worker alive
            _fail(job_id, e)


def _transcribe_worker():
    """Stage 2: transcribe the downloaded audio, strictly one video at a time: the GPU is never shared."""
    while True:
        with lock:
            job = dict(changed.wait_for(_downloaded_job))
            job_id = job["id"]
            jobs[job_id]["status"] = "loading"
            changed.notify_all()  # stage 1 may download the next video now
        try:
            core.get_model(job["model"])
            _update(job_id, status="transcribing", progress=0)
            out, language = core.transcribe(
                job["audio"], job["lang"], job["model"], job["translate"], job["timestamps"],
                title=job["title"], source=job["url"],
                on_progress=lambda f: _update(job_id, progress=f),
            )
            # The downloaded audio is only an intermediate file: remove it once the transcript exists.
            with lock:
                _delete_audio(job)
            _update(job_id, status="done", progress=1, language=language, file=str(out))
        except Exception as e:  # keep the worker alive
            _fail(job_id, e)


def _public(job):
    return {k: job.get(k) for k in PUBLIC_FIELDS}


@app.get("/")
def index():
    # A list of [code, name] pairs, not a dict: tojson sorts dict keys, which would lose the order.
    return render_template("index.html", languages=list(core.LANGUAGES.items()), models=core.MODELS,
                           default_model=core.default_model())


@app.get("/api/jobs")
def list_jobs():
    with lock:
        return jsonify({
            "jobs": [_public(jobs[i]) for i in order if i in jobs],
            "device": {k: core.device_info()[k] for k in ("device", "name", "note")},
        })


@app.post("/api/jobs")
def add_jobs():
    data = request.get_json(force=True) or {}
    model = data.get("model") if data.get("model") in core.MODELS else core.default_model()
    created = []
    for item in data.get("items", []):
        if not isinstance(item, dict):
            continue
        lang = item.get("lang")
        url = str(item.get("url", "")).strip()
        if not url.startswith(("http://", "https://")):
            continue
        job = {
            "id": uuid.uuid4().hex[:12],
            "url": url,
            "lang": lang if isinstance(lang, str) and lang in core.LANGUAGES else "auto",
            "model": model,
            "translate": bool(data.get("translate")),
            "timestamps": bool(data.get("timestamps")),
            "status": "queued",
            "progress": None,
        }
        with lock:
            jobs[job["id"]] = job
            order.append(job["id"])
        work_queue.put(job["id"])
        created.append(_public(job))
    return jsonify({"jobs": created})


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
    args = p.parse_args()

    # Only one copy may run, so two transcriptions never share the GPU at the same time.
    existing = _running_instance(args.port)
    if existing:
        print(f"\n  YouTube Video to Transcript is already running at {existing}", flush=True)
        print("  Opening that page instead of starting a second copy.\n", flush=True)
        if not args.no_browser:
            webbrowser.open(existing)
        return

    dev = core.device_info()
    print(f"\n  Running on: {dev['name']}", flush=True)
    if dev["note"]:
        print(f"  Note: {dev['note']}", flush=True)
    threading.Thread(target=_download_worker, daemon=True).start()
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
