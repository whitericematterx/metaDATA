"""file2video web backend (Flask). No database: jobs live in memory and temp files.

Flow:  POST /api/encode (or /api/decode)  ->  {id}
       GET  /api/jobs/<id>                ->  state + progress (poll this)
       GET  /api/jobs/<id>/download       ->  the finished file
       GET  /api/jobs/<id>/preview.png    ->  first video frame (encode jobs)
       DELETE /api/jobs/<id>              ->  clean up
"""

import os
import shutil
import tempfile
import threading
import time
import uuid

from flask import Flask, jsonify, request, send_file, send_from_directory

import codec

MAX_UPLOAD_MB = int(os.environ.get("F2V_MAX_MB", "2048"))
JOB_TTL_SECONDS = int(os.environ.get("F2V_JOB_TTL", str(30 * 60)))
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

JOBS = {}
LOCK = threading.Lock()


# --------------------------------------------------------------------------
# job bookkeeping
# --------------------------------------------------------------------------

def _new_job(kind):
    job_id = uuid.uuid4().hex
    job = {
        "id": job_id,
        "kind": kind,
        "state": "running",   # running | done | error
        "progress": 0.0,
        "error": None,
        "result": None,
        "dir": tempfile.mkdtemp(prefix="f2v_"),
        "output": None,
        "preview": None,
        "created": time.time(),
    }
    with LOCK:
        JOBS[job_id] = job
    return job


def _drop_job(job_id):
    with LOCK:
        job = JOBS.pop(job_id, None)
    if job:
        shutil.rmtree(job["dir"], ignore_errors=True)


def _sweeper():
    while True:
        time.sleep(60)
        cutoff = time.time() - JOB_TTL_SECONDS
        with LOCK:
            stale = [j for j, v in JOBS.items() if v["created"] < cutoff]
        for job_id in stale:
            _drop_job(job_id)


def _set_progress(job):
    def cb(p):
        job["progress"] = max(0.0, min(1.0, p))
    return cb


def _run_encode(job, src, name, width, height, fps):
    try:
        out = os.path.join(job["dir"], "video.mkv")
        preview = os.path.join(job["dir"], "preview.png")
        stats = codec.encode(src, name, out, width, height, fps,
                             preview_path=preview, progress=_set_progress(job))
        stats["download_name"] = codec.safe_filename(name) + ".mkv"
        job["output"] = out
        job["preview"] = preview if os.path.exists(preview) else None
        job["result"] = stats
        job["progress"] = 1.0
        job["state"] = "done"
    except codec.CodecError as e:
        job["error"], job["state"] = str(e), "error"
    except Exception as e:  # noqa: BLE001 - report anything unexpected to the UI
        job["error"], job["state"] = f"Unexpected error: {e}", "error"
    finally:
        try:
            os.remove(src)  # the upload is no longer needed
        except OSError:
            pass


def _run_decode(job, src):
    try:
        outdir = os.path.join(job["dir"], "out")
        os.makedirs(outdir)
        res = codec.decode(src, outdir, progress=_set_progress(job))
        job["output"] = res.pop("path")
        job["result"] = res
        job["progress"] = 1.0
        job["state"] = "done"
    except codec.CodecError as e:
        job["error"], job["state"] = str(e), "error"
    except Exception as e:  # noqa: BLE001
        job["error"], job["state"] = f"Unexpected error: {e}", "error"
    finally:
        try:
            os.remove(src)
        except OSError:
            pass


def _int_field(name, default, lo, hi):
    try:
        value = int(request.form.get(name, default))
    except (TypeError, ValueError):
        raise codec.CodecError(f"'{name}' must be a whole number.")
    if not lo <= value <= hi:
        raise codec.CodecError(f"'{name}' must be between {lo} and {hi}.")
    return value


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------

@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/api/config")
def config():
    return jsonify(
        max_upload_mb=MAX_UPLOAD_MB,
        ffmpeg=codec.ffmpeg_available(),
        job_ttl_minutes=JOB_TTL_SECONDS // 60,
    )


@app.post("/api/encode")
def encode_route():
    upload = request.files.get("file")
    if upload is None:
        return jsonify(error="No file was uploaded."), 400
    try:
        width = _int_field("width", 640, codec.MIN_DIM, codec.MAX_DIM)
        height = _int_field("height", 360, codec.MIN_DIM, codec.MAX_DIM)
        fps = _int_field("fps", 60, 1, 240)
        codec.check_geometry(width, height, fps)
    except codec.CodecError as e:
        return jsonify(error=str(e)), 400

    job = _new_job("encode")
    src = os.path.join(job["dir"], "input")
    upload.save(src)
    name = os.path.basename((upload.filename or "file").replace("\\", "/")) or "file"
    threading.Thread(target=_run_encode, args=(job, src, name, width, height, fps), daemon=True).start()
    return jsonify(id=job["id"])


@app.post("/api/decode")
def decode_route():
    upload = request.files.get("file")
    if upload is None:
        return jsonify(error="No file was uploaded."), 400
    job = _new_job("decode")
    src = os.path.join(job["dir"], "input_video")
    upload.save(src)
    threading.Thread(target=_run_decode, args=(job, src), daemon=True).start()
    return jsonify(id=job["id"])


def _get_job(job_id):
    with LOCK:
        return JOBS.get(job_id)


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    job = _get_job(job_id)
    if not job:
        return jsonify(error="Unknown or expired job."), 404
    return jsonify(
        id=job["id"], kind=job["kind"], state=job["state"], progress=job["progress"],
        error=job["error"], result=job["result"], has_preview=bool(job["preview"]),
    )


@app.get("/api/jobs/<job_id>/download")
def job_download(job_id):
    job = _get_job(job_id)
    if not job or job["state"] != "done" or not job["output"]:
        return jsonify(error="Nothing to download."), 404
    return send_file(job["output"], as_attachment=True, download_name=job["result"]["download_name"])


@app.get("/api/jobs/<job_id>/preview.png")
def job_preview(job_id):
    job = _get_job(job_id)
    if not job or not job["preview"]:
        return jsonify(error="No preview."), 404
    return send_file(job["preview"], mimetype="image/png")


@app.delete("/api/jobs/<job_id>")
def job_delete(job_id):
    _drop_job(job_id)
    return "", 204


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"That file is over the {MAX_UPLOAD_MB} MB upload limit."), 413


if __name__ == "__main__":
    if not codec.ffmpeg_available():
        print("WARNING: ffmpeg/ffprobe not found on PATH. Install ffmpeg first.")
    threading.Thread(target=_sweeper, daemon=True).start()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"file2video running at http://{host}:{port}")
    app.run(host=host, port=port, threaded=True)
