"""
session_api.py
--------------
Flask blueprint with the device-session endpoints of the PulmoScan API (api_spec.yaml, Task 13 "proposed" -> implemented):

    POST /api/sessions               multipart: meta (meta.json) + file (rec.wav)   -> 201 {session_id, ...}
    GET  /api/sessions               ?subject_code=&device_id=&status=&from=&to=&limit=
    GET  /api/sessions/<id>          session, recording, windows with predictions, aggregated result, labels
    GET  /api/sessions/<id>/audio    the stored WAV (the dashboard feeds it to /api/visualize)
    PUT  /api/sessions/<id>/label    {sound_label, diagnosis_label, clinician_code}
    GET  /api/models/active          model row (?device_id= for the model a device reported)

Registered by app.py:  app.register_blueprint(sessions_bp)
Storage location:      $PULMOSCAN_DATA_DIR (default: backend/data)
"""
import json
import os

from flask import Blueprint, jsonify, request, send_file

from session_store import SessionStore, StoreError, ValidationError, MAX_WAV_BYTES

sessions_bp = Blueprint("sessions", __name__)
_store = None


def get_store() -> SessionStore:
    global _store
    if _store is None:
        _store = SessionStore(os.environ.get("PULMOSCAN_DATA_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    return _store


def set_store(store: SessionStore):
    """Tests and scripts can inject a store that uses a temporary directory."""
    global _store
    _store = store


@sessions_bp.record_once
def _open_store_at_startup(state):
    """Create/open the database when the app starts, so a broken data directory fails at launch, not on the first request."""
    get_store()


@sessions_bp.errorhandler(StoreError)
def _store_error(e: StoreError):
    return jsonify(e.to_dict()), e.http


def _meta_from_request():
    if "meta" in request.files:
        raw = request.files["meta"].read(256 * 1024 + 1)
    elif "meta" in request.form:
        raw = request.form["meta"].encode("utf-8")
    else:
        raise ValidationError("multipart field 'meta' (meta.json) is missing", "meta")
    if len(raw) > 256 * 1024:
        raise ValidationError("meta.json larger than 256 kB", "meta")
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise ValidationError(f"meta is not valid JSON: {e}", "meta")


@sessions_bp.route("/api/sessions", methods=["POST"])
def create_session():
    meta = _meta_from_request()
    f = request.files.get("file")
    if f is None:
        raise ValidationError("multipart field 'file' (rec.wav) is missing", "file")
    wav = f.read(MAX_WAV_BYTES + 1)
    result = get_store().ingest(meta, wav)
    return jsonify(result), 201


@sessions_bp.route("/api/sessions", methods=["GET"])
def list_sessions():
    a = request.args
    rows = get_store().list_sessions(a.get("subject_code"), a.get("device_id"), a.get("status"), a.get("from"), a.get("to"),
                                     a.get("limit", 100))
    return jsonify({"success": True, "count": len(rows), "sessions": rows})


@sessions_bp.route("/api/sessions/<int:sid>", methods=["GET"])
def session_detail(sid):
    return jsonify(get_store().get_session(sid))


@sessions_bp.route("/api/sessions/<int:sid>/audio", methods=["GET"])
def session_audio(sid):
    path = get_store().audio_path(sid)
    if not os.path.exists(path):
        return jsonify({"success": False, "code": "not_found", "error": "audio file missing on disk"}), 404
    return send_file(path, mimetype="audio/wav", download_name=os.path.basename(path))


@sessions_bp.route("/api/sessions/<int:sid>/label", methods=["PUT"])
def session_label(sid):
    b = request.get_json(silent=True)
    if not isinstance(b, dict):
        raise ValidationError("JSON body expected: {sound_label, diagnosis_label, clinician_code}", "body")
    return jsonify(get_store().set_label(sid, b.get("clinician_code"), b.get("sound_label"), b.get("diagnosis_label")))


@sessions_bp.route("/api/models/active", methods=["GET"])
def active_model():
    return jsonify(get_store().active_model(request.args.get("device_id")))
