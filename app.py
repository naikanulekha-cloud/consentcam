import os
import time
import uuid
import base64
import socket
import secrets
import qrcode
from urllib.parse import urlparse
from flask import (
    Flask, render_template, Response, request,
    redirect, url_for, session, send_from_directory, jsonify
)
from werkzeug.security import generate_password_hash, check_password_hash

import database

CLOUD_MODE = os.environ.get("CONSENTCAM_CLOUD", "0") == "1"

# Camera and face-recognition dependencies are loaded only on the local computer.
if not CLOUD_MODE:
    import cv2
    import numpy as np
    from face_engine import FaceEngine
    from camera import Camera

app = Flask(__name__)
app.secret_key = os.environ.get("CONSENTCAM_SECRET_KEY") or secrets.token_hex(32)

database.init_db()

# Shared runtime state
consents = {}
consented_faces = {}
consented_names = {}

ACTIVE_VIEWERS = {}  # {token: {viewer_id: last_seen_timestamp}}
VIEWER_TTL_SECONDS = 15

PRESET_GIFS = [
    {"id": "clap", "label": "Clap", "url": "https://media.giphy.com/media/l4q8cJzGdR9J8w3hS/giphy.gif"},
    {"id": "wave", "label": "Wave", "url": "https://media.giphy.com/media/3o7TKMt1VVNkHV2PaE/giphy.gif"},
    {"id": "hype", "label": "Hype", "url": "https://media.giphy.com/media/artj92V8o75VPL7AeQ/giphy.gif"},
]

ALLOWED_AVATARS = {"cat", "fox", "robot", "shield", "spark"}
ALLOWED_THEMES = {"dark", "light", "neon", "warm"}
if CLOUD_MODE:
    face_engine = None
    camera = None
else:
    face_engine = FaceEngine()
    camera = Camera(face_engine, consented_faces, consented_names)

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def save_qr_image(url, token):
    
    os.makedirs(os.path.join("static", "qr"), exist_ok=True)
    rel_path = f"qr/{token}.png"
    full_path = os.path.join("static", "qr", f"{token}.png")
    qr = qrcode.QRCode(version=1, box_size=8, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    img.save(full_path)
    return f"static/{rel_path}"


def get_detailed_stats(host_id):
    conn = database.get_connection()
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM consent_sessions WHERE host_id = ?", (host_id,))
    total_sessions = cur.fetchone()[0]

    def count_status(statuses):
        placeholders = ",".join("?" for _ in statuses)
        cur.execute(
            f"""
            SELECT COUNT(*) FROM session_participants sp
            JOIN consent_sessions cs ON sp.session_token = cs.token
            WHERE cs.host_id = ? AND sp.status IN ({placeholders})
            """,
            [host_id] + list(statuses)
        )
        return cur.fetchone()[0]

    consented = count_status(["consented", "yes", "approved"])
    pending = count_status(["pending"])
    declined = count_status(["declined", "no"])
    withdrawn = count_status(["withdrawn"])

    conn.close()
    return {
        "total_sessions": total_sessions,
        "consented": consented,
        "pending": pending,
        "declined": declined,
        "withdrawn": withdrawn,
    }


def sync_recordings(user_id):
    os.makedirs("recordings", exist_ok=True)
    for fname in os.listdir("recordings"):
        if fname.endswith(".mp4") and not fname.startswith("_temp_"):
            database.add_recording(user_id, fname, fname)


def sync_camera_filters(user_id):
    blocked = [row[1] for row in database.get_blocked_words(user_id)]
    hidden = [row[1] for row in database.get_hidden_words(user_id)]
    if camera is not None:
        with camera.lock:
            camera.active_blocked_words = blocked
            camera.active_hidden_words = hidden
    return blocked, hidden


def public_base_url():
    """Return the public Render URL when configured, otherwise the local request URL."""
    configured = (os.environ.get("CONSENTCAM_BASE_URL") or "").strip().rstrip("/")
    return configured or request.url_root.rstrip("/")


def format_size(filepath):
    if not os.path.exists(filepath):
        return "0 MB"
    size_bytes = os.path.getsize(filepath)
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def clean_display_name(raw_name):
    cleaned = " ".join((raw_name or "").strip().split())
    return cleaned[:24] if cleaned else "Consented"


def clean_chat_text(raw_text):
    cleaned = " ".join((raw_text or "").strip().split())
    return cleaned[:240]


def is_safe_gif_url(url):
    if not url:
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def touch_viewer(token, viewer_id):
    now = time.time()
    room = ACTIVE_VIEWERS.setdefault(token, {})
    room[viewer_id] = now
    expired = [vid for vid, ts in room.items() if now - ts > VIEWER_TTL_SECONDS]
    for vid in expired:
        room.pop(vid, None)
    return len(room)


def has_private_access(session_row, req):
    visibility = session_row[6] if len(session_row) > 6 else "private"
    if visibility == "public":
        return True

    host_id = session_row[2]
    if "user_id" in session and session["user_id"] == host_id:
        return True

    token = session_row[1]
    if session.get(f"live_auth_{token}"):
        return True

    access_code = (session_row[7] if len(session_row) > 7 else "") or ""
    allowed_raw = (session_row[8] if len(session_row) > 8 else "") or ""
    allowed_set = {item.strip().lower() for item in allowed_raw.split(",") if item.strip()}

    provided_code = (req.form.get("access_code") or req.args.get("code") or "").strip()
    viewer_id = (req.form.get("viewer_id") or req.args.get("viewer_id") or "").strip().lower()

    code_ok = bool(access_code) and provided_code == access_code
    viewer_ok = bool(allowed_set) and bool(viewer_id) and viewer_id in allowed_set

    if code_ok or viewer_ok:
        session[f"live_auth_{token}"] = True
        return True
    return False


# --- Landing & Auth Routes ---

@app.route("/")
def index():
    if os.path.exists(os.path.join("templates", "index.html")):
        return render_template("index.html")
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            error = "Username and password are required."
        else:
            pw_hash = generate_password_hash(password)
            if database.create_user(username, pw_hash, email):
                user = database.get_user(username)
                session["user_id"] = user[0]
                session["username"] = user[1]
                sync_camera_filters(user[0])
                return redirect(url_for("dashboard"))
            else:
                error = "Username already exists."

    return render_template("register.html", error=error)


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        identifier = (request.form.get("login") or request.form.get("username") or "").strip()
        password = request.form.get("password", "")

        user = database.get_user(identifier)
        if user and check_password_hash(user[3], password):
            session["user_id"] = user[0]
            session["username"] = user[1]
            sync_camera_filters(user[0])
            return redirect(url_for("dashboard"))
        else:
            error = "Invalid username/email or password."

    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# --- Dashboard & Consent Session Controls ---

@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect(url_for("login"))

    user_id = session["user_id"]
    username = session.get("username", "Host")
    prefs = database.get_host_preferences(user_id)
    blocked_words_list, hidden_words_list = sync_camera_filters(user_id)

    latest = database.get_latest_session_for_host(user_id)
    if latest and latest[3] == "active":
        token = latest[1]
        stream_name = latest[5] or "ConsentCam Live"
        visibility = latest[6] or "private"
    else:
        token = database.create_consent_session(user_id)
        stream_name = "ConsentCam Live"
        visibility = "private"

    if token not in consents:
        consents[token] = False

    if CLOUD_MODE:
        base_url = public_base_url()
        link = f"{base_url}/consent/{token}"
        live_link = f"{base_url}/live/{token}"
    else:
        local_ip = get_local_ip()
        port = request.environ.get("SERVER_PORT", "5000")
        scheme = "https" if (os.path.exists("consentcam-cert.pem") and os.path.exists("consentcam-key.pem")) else request.scheme
        link = f"{scheme}://{local_ip}:{port}/consent/{token}"
        live_link = f"{scheme}://{local_ip}:{port}/live/{token}"
    qr_path = save_qr_image(link, token)

    sync_recordings(user_id)
    recordings = database.get_user_recordings(user_id)
    stats = get_detailed_stats(user_id)
    participant_count = len(consented_faces)

    return render_template(
        "dashboard.html",
        username=username,
        token=token,
        link=link,
        live_link=live_link,
        qr_path=qr_path,
        stats=stats,
        video_count=len(recordings),
        participant_count=participant_count,
        stream_name=stream_name,
        visibility=visibility,
        avatar=prefs["avatar"],
        theme=prefs["theme"],
        text_blur_enabled=(camera.text_blur_enabled if camera is not None else False),
        front_camera_mirrored=(camera.front_camera_mirrored if camera is not None else True),
        blocked_words_count=len(blocked_words_list),
        hidden_words_count=len(hidden_words_list),
    )


@app.route("/create_consent", methods=["GET", "POST"])
def create_consent():
    if "user_id" not in session:
        return redirect(url_for("login"))

    user_id = session["user_id"]
    latest = database.get_latest_session_for_host(user_id)
    if latest and latest[3] == "active":
        old_token = latest[1]
        database.end_consent_session(old_token)
        consents.pop(old_token, None)
        consented_faces.pop(old_token, None)
        consented_names.pop(old_token, None)

    stream_name = clean_display_name(request.form.get("stream_name") or "ConsentCam Live")
    visibility = request.form.get("visibility", "private")
    if visibility not in ("public", "private"):
        visibility = "private"
    access_code = (request.form.get("access_code") or "").strip()
    allowed_viewers = (request.form.get("allowed_viewers") or "").strip()

    new_token = database.create_consent_session(
        host_id=user_id,
        stream_name=stream_name,
        visibility=visibility,
        access_code=access_code,
        allowed_viewers=allowed_viewers,
    )
    consents[new_token] = False
    return redirect(url_for("dashboard"))


@app.route("/end_session/<token>", methods=["POST"])
def end_session(token):
    if "user_id" not in session:
        return redirect(url_for("login"))

    database.end_consent_session(token)
    consents.pop(token, None)
    consented_faces.pop(token, None)
    consented_names.pop(token, None)
    ACTIVE_VIEWERS.pop(token, None)
    return redirect(url_for("dashboard"))


# --- Create Live, Live Room, Viewer Heartbeat & Text/GIF Chat ---

@app.route("/create_live", methods=["GET", "POST"])
def create_live():
    if "user_id" not in session:
        return redirect(url_for("login"))

    user_id = session["user_id"]
    prefs = database.get_host_preferences(user_id)

    if request.method == "POST":
        stream_name = clean_display_name(request.form.get("stream_name") or "ConsentCam Live")
        visibility = request.form.get("visibility", "private")
        if visibility not in ("public", "private"):
            visibility = "private"
        access_code = (request.form.get("access_code") or "").strip()
        allowed_viewers = (request.form.get("allowed_viewers") or "").strip()
        session_mode = request.form.get("session_mode", "live_and_record")
        if session_mode not in ("live_and_record", "live_only", "record_only"):
            session_mode = "live_and_record"
        if CLOUD_MODE:
            session_mode = "live_only"

        avatar = request.form.get("avatar", prefs["avatar"])
        theme = request.form.get("theme", prefs["theme"])
        if avatar not in ALLOWED_AVATARS:
            avatar = "cat"
        if theme not in ALLOWED_THEMES:
            theme = "dark"

        database.update_host_preferences(user_id, avatar=avatar, theme=theme)
        blocked_words, _ = sync_camera_filters(user_id)

        latest = database.get_latest_session_for_host(user_id)
        if latest and latest[3] == "active":
            database.end_consent_session(latest[1])

        token = database.create_live_session(
            host_id=user_id,
            stream_name=stream_name,
            visibility=visibility,
            access_code=access_code,
            allowed_viewers=allowed_viewers,
            session_mode=session_mode,
        )
        consents[token] = False

        if camera is not None and session_mode in ("live_and_record", "record_only"):
            camera.start_recording(blocked_words=blocked_words, censor_mode=session.get("censor_mode", "bleep"))

        if session_mode == "record_only":
            return redirect(url_for("camera_page"))
        return redirect(url_for("live_room", token=token))

    return render_template(
        "create_live.html",
        username=session.get("username", "Host"),
        avatars=sorted(ALLOWED_AVATARS),
        themes=sorted(ALLOWED_THEMES),
        current_avatar=prefs["avatar"],
        current_theme=prefs["theme"],
    )


@app.route("/live/<token>", methods=["GET", "POST"])
def live_room(token):
    session_row = database.get_consent_session(token)
    if not session_row:
        return "Live session not found.", 404

    if request.method == "POST" and not has_private_access(session_row, request):
        return render_template("live_unlock.html", token=token, error="Invalid access code or not on allowed viewer list.")

    if not has_private_access(session_row, request):
        return render_template("live_unlock.html", token=token, error=None)

    host_id = session_row[2]
    sync_camera_filters(host_id)
    prefs = database.get_host_preferences(host_id)
    is_host = ("user_id" in session and session["user_id"] == host_id)

    viewer_id = session.get("viewer_id") or str(uuid.uuid4())
    session["viewer_id"] = viewer_id
    viewer_count = touch_viewer(token, viewer_id)

    return render_template(
        "live_room.html",
        token=token,
        stream_name=session_row[5] or "ConsentCam Live",
        visibility=session_row[6] or "private",
        viewer_count=viewer_count,
        preset_gifs=PRESET_GIFS,
        is_host=is_host,
        avatar=prefs["avatar"],
        theme=prefs["theme"],
    )


@app.route("/api/live/<token>/heartbeat", methods=["POST"])
def live_heartbeat(token):
    session_row = database.get_consent_session(token)
    if not session_row:
        return jsonify({"error": "Not found"}), 404
    viewer_id = session.get("viewer_id") or str(uuid.uuid4())
    session["viewer_id"] = viewer_id
    count = touch_viewer(token, viewer_id)
    return jsonify({"viewer_count": count})


@app.route("/api/chat/<token>", methods=["GET"])
def get_session_chat(token):
    if not database.get_consent_session(token):
        return jsonify({"error": "Invalid session."}), 404

    try:
        after_id = int(request.args.get("after_id", 0))
    except ValueError:
        after_id = 0

    messages = database.get_chat_messages(token, after_id=after_id)
    return jsonify({"messages": messages})


@app.route("/api/chat/<token>", methods=["POST"])
def post_session_chat(token):
    session_row = database.get_consent_session(token)
    if not session_row or session_row[3] == "ended":
        return jsonify({"error": "Session unavailable."}), 400

    data = request.get_json(silent=True) or request.form
    text = clean_chat_text(data.get("message"))
    gif_url = (data.get("gif_url") or "").strip()
    preset_id = (data.get("preset_gif") or "").strip()

    if preset_id:
        match = next((g for g in PRESET_GIFS if g["id"] == preset_id), None)
        if match:
            gif_url = match["url"]

    if gif_url and not is_safe_gif_url(gif_url):
        return jsonify({"error": "Invalid GIF URL."}), 400

    if not text and not gif_url:
        return jsonify({"error": "Enter a message or pick a GIF."}), 400

    msg_type = "gif" if gif_url else "text"
    is_host = ("user_id" in session and session["user_id"] == session_row[2])
    default_guest = consented_names.get(token) or "Viewer"
    sender_name = session.get("username", "Host") if is_host else clean_display_name(data.get("sender_name") or default_guest)
    sender_role = "host" if is_host else "viewer"

    database.add_chat_message(token, sender_name, sender_role, msg_type, text, gif_url)
    return jsonify({"ok": True}), 201


@app.route("/api/text_blur/toggle", methods=["POST"])
def toggle_text_blur():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    if camera is None:
        return jsonify({"error": "The camera is available when ConsentCam runs locally on your computer."}), 503

    data = request.get_json(silent=True) or request.form
    with camera.lock:
        if "enabled" in data:
            camera.text_blur_enabled = str(data.get("enabled")).lower() in ("1", "true", "yes", "on")
        if "mirrored" in data:
            camera.front_camera_mirrored = str(data.get("mirrored")).lower() in ("1", "true", "yes", "on")

    _, hidden = sync_camera_filters(session["user_id"])
    return jsonify({
        "ok": True,
        "text_blur_enabled": camera.text_blur_enabled,
        "front_camera_mirrored": camera.front_camera_mirrored,
        "hidden_words_count": len(hidden),
    })


@app.route("/api/preferences", methods=["POST"])
def update_preferences():
    if "user_id" not in session:
        return redirect(url_for("login"))

    user_id = session["user_id"]
    prefs = database.get_host_preferences(user_id)
    avatar = request.form.get("avatar", prefs["avatar"])
    theme = request.form.get("theme", prefs["theme"])
    if avatar not in ALLOWED_AVATARS:
        avatar = prefs["avatar"]
    if theme not in ALLOWED_THEMES:
        theme = prefs["theme"]

    database.update_host_preferences(user_id, avatar=avatar, theme=theme)

    stream_name = (request.form.get("stream_name") or "").strip()
    latest = database.get_latest_session_for_host(user_id)
    if latest and latest[3] == "active" and stream_name:
        database.update_session_details(latest[1], stream_name=clean_display_name(stream_name))

    return redirect(url_for("dashboard"))


# --- Live Camera & Recording (Combined Record Videos + Create Link View) ---

@app.route("/camera")
def camera_page():
    if "user_id" not in session:
        return redirect(url_for("login"))
    if camera is None:
        if CLOUD_MODE:
            latest = database.get_latest_session_for_host(session["user_id"])
            token = latest[1] if latest and latest[3] == "active" else None
            return render_template(
                "browser_camera.html",
                username=session.get("username", "Host"),
                token=token,
            )
        return "The live camera and recording features are unavailable in this mode.", 503

    user_id = session["user_id"]
    prefs = database.get_host_preferences(user_id)
    sync_camera_filters(user_id)

    latest = database.get_latest_session_for_host(user_id)
    if latest and latest[3] == "active":
        token = latest[1]
        stream_name = latest[5] or "ConsentCam Live"
        visibility = latest[6] or "private"
    else:
        token = database.create_consent_session(user_id)
        stream_name = "ConsentCam Live"
        visibility = "private"

    if CLOUD_MODE:
        base_url = public_base_url()
        link = f"{base_url}/consent/{token}"
        live_link = f"{base_url}/live/{token}"
    else:
        local_ip = get_local_ip()
        port = request.environ.get("SERVER_PORT", "5000")
        scheme = "https" if (os.path.exists("consentcam-cert.pem") and os.path.exists("consentcam-key.pem")) else request.scheme
        link = f"{scheme}://{local_ip}:{port}/consent/{token}"
        live_link = f"{scheme}://{local_ip}:{port}/live/{token}"
    qr_path = save_qr_image(link, token)

    return render_template(
        "camera.html",
        username=session.get("username", "Host"),
        token=token,
        link=link,
        live_link=live_link,
        qr_path=qr_path,
        stream_name=stream_name,
        visibility=visibility,
        avatar=prefs["avatar"],
        theme=prefs["theme"],
        text_blur_enabled=camera.text_blur_enabled,
        front_camera_mirrored=camera.front_camera_mirrored,
        is_recording=camera.recording,
    )


@app.route("/video_feed")
def video_feed():
    if camera is None:
        return "Camera is available in local mode only.", 503
    if "user_id" in session:
        sync_camera_filters(session["user_id"])
    return Response(
        camera.generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/start_recording", methods=["POST"])
def start_recording():
    if "user_id" not in session:
        return "Unauthorized", 401
    if camera is None:
        return "Recording is available when ConsentCam runs locally on your computer.", 503
    blocked_words, _ = sync_camera_filters(session["user_id"])
    censor_mode = session.get("censor_mode", "bleep")
    success, filepath = camera.start_recording(blocked_words=blocked_words, censor_mode=censor_mode)
    if success:
        return "Recording started..."
    return "Could not start recording.", 500


@app.route("/stop_recording", methods=["POST"])
def stop_recording():
    if "user_id" not in session:
        return "Unauthorized", 401
    if camera is None:
        return "Recording is available when ConsentCam runs locally on your computer.", 503
    filepath = camera.stop_recording()
    print("[RECORDING] stop_recording returned:", filepath)
    if filepath and os.path.exists(filepath):
        fname = os.path.basename(filepath)
        database.add_recording(session["user_id"], fname, fname)
        return f"Saved: {fname}"
    return "Recording stopped, but video file was not saved. Check terminal logs.", 500


# --- Participant Mobile Consent & Face Registration ---

@app.route("/consent/<token>", methods=["GET", "POST"])
def consent(token):
    session_row = database.get_consent_session(token)
    if not session_row:
        return render_template("consent.html", invalid_link=True)

    host_id = session_row[2]
    session_status = session_row[3]
    host_user = database.get_user_by_id(host_id)
    host_username = host_user[1] if host_user else "Host"

    if session_status == "ended":
        return render_template(
            "consent.html",
            session_ended=True,
            host_username=host_username
        )

    consent_given = session.get(f"consent_{token}", consents.get(token, None))

    if request.method == "POST":
        choice = request.form.get("choice")

        if choice == "yes":
            session[f"consent_{token}"] = True
            consents[token] = True
            consent_given = True
            database.update_participant_status(token, "consented")
        elif choice == "no":
            session[f"consent_{token}"] = False
            consents[token] = False
            consent_given = False
            consented_faces.pop(token, None)
            consented_names.pop(token, None)
            database.update_participant_status(token, "declined")
        elif choice == "withdraw":
            session[f"consent_{token}"] = False
            consents[token] = False
            consent_given = False
            consented_faces.pop(token, None)
            consented_names.pop(token, None)
            database.update_participant_status(token, "withdrawn")

    return render_template(
        "consent.html",
        token=token,
        host_username=host_username,
        consent_given=consent_given,
        invalid_link=False,
        session_ended=False
    )


@app.route("/register_face", methods=["POST"])
def register_face():
    if face_engine is None:
        return "Face registration is available when ConsentCam runs locally with its face models.", 503
    token = request.form.get("token")
    display_name = clean_display_name(request.form.get("display_name"))

    session_info = database.get_consent_session(token)
    if not session_info:
        return "Invalid consent token.", 400
    if session_info[3] == "ended":
        return "This consent session has ended.", 400

    if not consents.get(token):
        if session.get(f"consent_{token}"):
            consents[token] = True
        else:
            return "Consent has not been given.", 400

    image_file = request.files.get("image")
    image_data = request.form.get("image")

    if image_file is not None:
        image_bytes = image_file.read()
    elif image_data is not None:
        try:
            image_bytes = base64.b64decode(image_data.split(",", 1)[1])
        except Exception:
            return "Could not read image.", 400
    else:
        return "No image received.", 400

    image_array = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    if image_array is None:
        return "Could not read image.", 400

    faces = face_engine.get_faces(image_array)

    if len(faces) == 0:
        return "No face detected.", 400

    if len(faces) > 1:
        return "Please provide a photo with only one face.", 400

    feature = face_engine.get_feature_from_face(image_array, faces[0])
    consented_faces[token] = feature
    consented_names[token] = display_name
    database.update_participant_status(token, "consented")
    print(f"[CONSENT] Registered face embedding for token={token} with display_name='{display_name}'")
    return "Face registered successfully!"


# --- Recorded Lives Management & Sharing ---

@app.route("/recordings")
def recordings():
    if "user_id" not in session:
        return redirect(url_for("login"))

    user_id = session["user_id"]
    sync_recordings(user_id)
    raw_videos = database.get_user_recordings(user_id)

    videos = []
    for row in raw_videos:
        filepath = os.path.join("recordings", row[2])
        videos.append({
            "id": row[0],
            "filename": row[2],
            "title": row[3] or row[2],
            "share_token": row[4],
            "created_at": row[5],
            "size_label": format_size(filepath)
        })

    return render_template(
        "recordings.html",
        username=session.get("username", "Host"),
        videos=videos,
        message=request.args.get("message")
    )


@app.route("/recordings/<path:filename>")
def serve_recording(filename):
    if "user_id" not in session:
        return redirect(url_for("login"))
    return send_from_directory("recordings", filename)


@app.route("/stream_recording/<int:rec_id>")
def stream_recording(rec_id):
    if "user_id" not in session:
        return redirect(url_for("login"))
    rec = database.get_recording_by_id(rec_id)
    if not rec or rec[1] != session["user_id"]:
        return "Recording not found.", 404
    return send_from_directory("recordings", rec[2], mimetype="video/mp4", conditional=True)


@app.route("/rename_recording/<int:rec_id>", methods=["POST"])
def rename_recording(rec_id):
    if "user_id" not in session:
        return redirect(url_for("login"))
    new_title = request.form.get("title", "").strip()
    if new_title:
        database.rename_recording(rec_id, new_title)
    return redirect(url_for("recordings", message="Recorded live renamed."))


@app.route("/delete_recording/<int:rec_id>", methods=["POST"])
def delete_recording(rec_id):
    if "user_id" not in session:
        return redirect(url_for("login"))
    rec = database.get_recording_by_id(rec_id)
    if rec and rec[1] == session["user_id"]:
        filepath = os.path.join("recordings", rec[2])
        if os.path.exists(filepath):
            os.remove(filepath)
        database.delete_recording_record(rec_id)
    return redirect(url_for("recordings", message="Recorded live deleted."))


@app.route("/share/<share_token>")
def share_recording(share_token):
    rec = database.get_recording_by_share_token(share_token)
    if not rec:
        return "Recording not found.", 404
    return send_from_directory("recordings", rec[2])


# --- Page 1: Block Words (Spoken Audio Bleep / Silence) ---

@app.route("/blocked_words", methods=["GET", "POST"])
def blocked_words():
    if "user_id" not in session:
        return redirect(url_for("login"))

    user_id = session["user_id"]
    message = None
    error = None

    if request.method == "POST":
        action = request.form.get("action", "add")
        if action == "set_mode":
            mode = request.form.get("censor_mode", "bleep")
            session["censor_mode"] = mode if mode in ("bleep", "silence") else "bleep"
            if camera is not None:
                with camera.lock:
                    camera.censor_mode = session["censor_mode"]
            message = f"Audio censor mode set to '{session['censor_mode'].title()}'."
        else:
            raw_input = request.form.get("word", "").strip()
            if raw_input:
                items = [w.strip() for w in raw_input.split(",") if w.strip()]
                added = sum(1 for w in items if database.add_blocked_word(user_id, w))
                message = f"Added {added} spoken word(s) to Block Words."
            else:
                error = "Please enter a word or phrase to block when spoken."

    words = database.get_blocked_words(user_id)
    sync_camera_filters(user_id)
    return render_template(
        "blocked_words.html",
        username=session.get("username", "Host"),
        words=words,
        censor_mode=session.get("censor_mode", "bleep"),
        filter_ready=(camera.whisper_model is not None if camera is not None else False),
        message=message,
        error=error
    )


@app.route("/delete_blocked_word/<int:word_id>", methods=["POST"])
def delete_blocked_word(word_id):
    if "user_id" not in session:
        return redirect(url_for("login"))
    database.delete_blocked_word(word_id, session["user_id"])
    sync_camera_filters(session["user_id"])
    return redirect(url_for("blocked_words"))


# --- Page 2: Hide Words (Visual Camera Lens Blur) ---

@app.route("/hide_words", methods=["GET", "POST"])
def hide_words():
    if "user_id" not in session:
        return redirect(url_for("login"))

    user_id = session["user_id"]
    message = None
    error = None

    if request.method == "POST":
        action = request.form.get("action", "add")
        if action == "toggle_text_blur":
            if camera is not None:
                with camera.lock:
                    camera.text_blur_enabled = request.form.get("text_blur_enabled") == "1"
                    camera.front_camera_mirrored = request.form.get("front_camera_mirrored") == "1"
                message = "Camera lens blur settings updated."
            else:
                message = "Camera lens settings are available in local mode. Your word list was not changed."
        else:
            raw_input = request.form.get("word", "").strip()
            if raw_input:
                items = [w.strip() for w in raw_input.split(",") if w.strip()]
                added = sum(1 for w in items if database.add_hidden_word(user_id, w))
                message = f"Added {added} word(s) to Hide Words (camera lens blur)."
            else:
                error = "Please enter a word or phrase to blur on camera."

    words = database.get_hidden_words(user_id)
    sync_camera_filters(user_id)
    return render_template(
        "hide_words.html",
        username=session.get("username", "Host"),
        words=words,
        ocr_ready=(camera.text_blurrer.ready if camera is not None else False),
        text_blur_enabled=(camera.text_blur_enabled if camera is not None else False),
        front_camera_mirrored=(camera.front_camera_mirrored if camera is not None else True),
        message=message,
        error=error
    )


@app.route("/delete_hidden_word/<int:word_id>", methods=["POST"])
def delete_hidden_word(word_id):
    if "user_id" not in session:
        return redirect(url_for("login"))
    database.delete_hidden_word(word_id, session["user_id"])
    sync_camera_filters(session["user_id"])
    return redirect(url_for("hide_words"))


# --- Account Settings ---

@app.route("/settings", methods=["GET", "POST"])
def settings():
    if "user_id" not in session:
        return redirect(url_for("login"))

    user_id = session["user_id"]
    user = database.get_user_by_id(user_id)
    success = None
    error = None

    if request.method == "POST":
        action = request.form.get("action")
        if action == "update_profile":
            new_username = request.form.get("username", "").strip()
            new_email = request.form.get("email", "").strip()
            if new_username and database.update_user_profile(user_id, new_username, new_email):
                session["username"] = new_username
                success = "Profile updated."
                user = database.get_user_by_id(user_id)
            else:
                error = "Could not update profile."
        elif action == "update_password":
            new_pw = request.form.get("new_password", "")
            if new_pw:
                database.update_user_password(user_id, generate_password_hash(new_pw))
                success = "Password updated."
        elif action == "delete_account":
            database.delete_user_account(user_id)
            session.clear()
            return redirect(url_for("register"))

    return render_template(
        "settings.html",
        username=user[1] if user else session.get("username", "Host"),
        email=user[2] if user and len(user) > 2 else "",
        success=success,
        error=error
    )


if __name__ == "__main__":
    cert_file = "consentcam-cert.pem"
    key_file = "consentcam-key.pem"
    if os.path.exists(cert_file) and os.path.exists(key_file):
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True, ssl_context=(cert_file, key_file))
    else:
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)