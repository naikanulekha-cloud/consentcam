import os
import sqlite3
import uuid

DB_PATH = os.environ.get("CONSENTCAM_DB_PATH", "consentcam.db")


def get_connection():
    return sqlite3.connect(DB_PATH)


def _ensure_column(cur, table, column, col_def):
    cur.execute(f"PRAGMA table_info({table})")
    existing = {row[1] for row in cur.fetchall()}
    if column not in existing:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT,
            password_hash TEXT NOT NULL,
            avatar TEXT NOT NULL DEFAULT 'cat',
            theme TEXT NOT NULL DEFAULT 'dark',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Safely migrate older users table if columns were missing
    _ensure_column(cur, "users", "email", "TEXT")
    _ensure_column(cur, "users", "avatar", "TEXT NOT NULL DEFAULT 'cat'")
    _ensure_column(cur, "users", "theme", "TEXT NOT NULL DEFAULT 'dark'")
    _ensure_column(cur, "users", "created_at", "TIMESTAMP")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS consent_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            token TEXT UNIQUE NOT NULL,
            host_id INTEGER NOT NULL,
            status TEXT DEFAULT 'active',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            stream_name TEXT NOT NULL DEFAULT 'ConsentCam Live',
            visibility TEXT NOT NULL DEFAULT 'private',
            access_code TEXT DEFAULT '',
            allowed_viewers TEXT DEFAULT '',
            session_mode TEXT NOT NULL DEFAULT 'live_and_record'
        )
    """)

    # Safely migrate older consent_sessions table
    _ensure_column(cur, "consent_sessions", "stream_name", "TEXT NOT NULL DEFAULT 'ConsentCam Live'")
    _ensure_column(cur, "consent_sessions", "visibility", "TEXT NOT NULL DEFAULT 'private'")
    _ensure_column(cur, "consent_sessions", "access_code", "TEXT DEFAULT ''")
    _ensure_column(cur, "consent_sessions", "allowed_viewers", "TEXT DEFAULT ''")
    _ensure_column(cur, "consent_sessions", "session_mode", "TEXT NOT NULL DEFAULT 'live_and_record'")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS session_participants (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_token TEXT NOT NULL,
            participant_label TEXT,
            status TEXT DEFAULT 'pending',
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS consent (
            token TEXT PRIMARY KEY,
            consented INTEGER DEFAULT 0
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS recordings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id INTEGER NOT NULL,
            filename TEXT UNIQUE NOT NULL,
            title TEXT,
            share_token TEXT UNIQUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Safely migrate older recordings table if title/share_token/created_at columns were missing
    _ensure_column(cur, "recordings", "title", "TEXT")
    _ensure_column(cur, "recordings", "share_token", "TEXT")
    _ensure_column(cur, "recordings", "created_at", "TIMESTAMP")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS blocked_words (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id INTEGER NOT NULL,
            word TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS hidden_words (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id INTEGER NOT NULL,
            word TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(owner_id, word)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_token TEXT NOT NULL,
            sender_name TEXT NOT NULL,
            sender_role TEXT NOT NULL DEFAULT 'viewer',
            msg_type TEXT NOT NULL DEFAULT 'text',
            message TEXT NOT NULL DEFAULT '',
            gif_url TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


# --- User Functions ---

def create_user(username, password_hash, email=None, avatar="cat", theme="dark"):
    clean_username = username.strip()
    clean_email = email.strip() if email else None
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT id FROM users WHERE LOWER(username) = LOWER(?)",
            (clean_username,)
        )
        if cur.fetchone() is not None:
            return False

        cur.execute(
            "INSERT INTO users (username, email, password_hash, avatar, theme) VALUES (?, ?, ?, ?, ?)",
            (clean_username, clean_email, password_hash, avatar, theme)
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def get_user(identifier):
    clean_id = identifier.strip()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, username, email, password_hash, created_at
        FROM users
        WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)
        """,
        (clean_id, clean_id)
    )
    row = cur.fetchone()
    conn.close()
    if row:
        uid, uname, col2, col3, created_at = row
        if not col3 and col2 and (col2.startswith("scrypt:") or col2.startswith("pbkdf2:")):
            return (uid, uname, None, col2, created_at)
    return row


def get_user_by_id(user_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, username, email, password_hash, created_at FROM users WHERE id = ?",
        (user_id,)
    )
    row = cur.fetchone()
    conn.close()
    if row:
        uid, uname, col2, col3, created_at = row
        if not col3 and col2 and (col2.startswith("scrypt:") or col2.startswith("pbkdf2:")):
            return (uid, uname, None, col2, created_at)
    return row


def get_host_preferences(user_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT avatar, theme FROM users WHERE id = ?", (user_id,))
    row = cur.fetchone()
    conn.close()
    if row:
        return {"avatar": row[0] or "cat", "theme": row[1] or "dark"}
    return {"avatar": "cat", "theme": "dark"}


def update_host_preferences(user_id, avatar=None, theme=None):
    current = get_host_preferences(user_id)
    new_avatar = avatar if avatar else current["avatar"]
    new_theme = theme if theme else current["theme"]
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "UPDATE users SET avatar = ?, theme = ? WHERE id = ?",
        (new_avatar, new_theme, user_id)
    )
    conn.commit()
    conn.close()
    return True


def update_user_profile(user_id, username, email=None):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "UPDATE users SET username = ?, email = ? WHERE id = ?",
            (username.strip(), email, user_id)
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def update_user_password(user_id, new_password_hash):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "UPDATE users SET password_hash = ? WHERE id = ?",
        (new_password_hash, user_id)
    )
    conn.commit()
    conn.close()
    return True


def delete_user_account(user_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()
    return True


# --- Consent Session & Participant Functions ---

def create_consent_session(
    host_id,
    token=None,
    stream_name="ConsentCam Live",
    visibility="private",
    access_code="",
    allowed_viewers="",
    session_mode="live_and_record",
):
    if token is None:
        token = str(uuid.uuid4())
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO consent_sessions (
            token, host_id, status, stream_name, visibility, access_code, allowed_viewers, session_mode
        )
        VALUES (?, ?, 'active', ?, ?, ?, ?, ?)
        """,
        (
            token,
            host_id,
            stream_name,
            visibility,
            access_code or "",
            allowed_viewers or "",
            session_mode,
        )
    )
    cur.execute(
        "INSERT OR REPLACE INTO consent (token, consented) VALUES (?, 0)",
        (token,)
    )
    conn.commit()
    conn.close()
    return token


def create_live_session(
    host_id,
    stream_name="ConsentCam Live",
    visibility="private",
    access_code="",
    allowed_viewers="",
    session_mode="live_and_record",
    token=None,
):
    return create_consent_session(
        host_id=host_id,
        token=token,
        stream_name=stream_name,
        visibility=visibility,
        access_code=access_code,
        allowed_viewers=allowed_viewers,
        session_mode=session_mode,
    )


def get_consent_session(token):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, token, host_id, status, created_at,
               stream_name, visibility, access_code, allowed_viewers, session_mode
        FROM consent_sessions
        WHERE token = ?
        """,
        (token,)
    )
    row = cur.fetchone()
    conn.close()
    return row


def get_link_by_token(token):
    return get_consent_session(token)


def get_latest_session_for_host(host_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, token, host_id, status, created_at,
               stream_name, visibility, access_code, allowed_viewers, session_mode
        FROM consent_sessions
        WHERE host_id = ?
        ORDER BY id DESC LIMIT 1
        """,
        (host_id,)
    )
    row = cur.fetchone()
    conn.close()
    return row


def update_session_details(token, stream_name=None, visibility=None, access_code=None, allowed_viewers=None, session_mode=None):
    row = get_consent_session(token)
    if not row:
        return False
    new_name = stream_name if stream_name is not None else row[5]
    new_vis = visibility if visibility is not None else row[6]
    new_code = access_code if access_code is not None else (row[7] or "")
    new_allowed = allowed_viewers if allowed_viewers is not None else (row[8] or "")
    new_mode = session_mode if session_mode is not None else (row[9] or "live_and_record")

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE consent_sessions
        SET stream_name = ?, visibility = ?, access_code = ?, allowed_viewers = ?, session_mode = ?
        WHERE token = ?
        """,
        (new_name, new_vis, new_code, new_allowed, new_mode, token)
    )
    conn.commit()
    conn.close()
    return True


def update_participant_status(token, status, participant_label="Participant"):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id FROM session_participants WHERE session_token = ?",
        (token,)
    )
    existing = cur.fetchone()
    if existing:
        cur.execute(
            "UPDATE session_participants SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (status, existing[0])
        )
    else:
        cur.execute(
            "INSERT INTO session_participants (session_token, participant_label, status) VALUES (?, ?, ?)",
            (token, participant_label, status)
        )

    consented_val = 1 if status in ("consented", "yes", "approved") else 0
    cur.execute(
        "INSERT OR REPLACE INTO consent (token, consented) VALUES (?, ?)",
        (token, consented_val)
    )
    conn.commit()
    conn.close()


def end_consent_session(token_or_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "UPDATE consent_sessions SET status = 'ended' WHERE token = ? OR id = ?",
        (str(token_or_id), token_or_id)
    )
    conn.commit()
    conn.close()


def get_host_stats(host_id):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM consent_sessions WHERE host_id = ?", (host_id,))
    total_sessions = cur.fetchone()[0]

    cur.execute("""
        SELECT COUNT(*) FROM session_participants sp
        JOIN consent_sessions cs ON sp.session_token = cs.token
        WHERE cs.host_id = ? AND sp.status IN ('consented', 'yes', 'approved')
    """, (host_id,))
    consented_count = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM recordings WHERE owner_id = ?", (host_id,))
    total_recordings = cur.fetchone()[0]

    conn.close()
    return {
        "total_sessions": total_sessions,
        "consented_count": consented_count,
        "total_recordings": total_recordings
    }


# --- Recordings Functions ---

def add_recording(owner_id, filename, title=None, share_token=None):
    if share_token is None:
        share_token = str(uuid.uuid4())
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT OR IGNORE INTO recordings (owner_id, filename, title, share_token) VALUES (?, ?, ?, ?)",
        (owner_id, filename, title or filename, share_token)
    )
    conn.commit()
    cur.execute("SELECT id FROM recordings WHERE filename = ?", (filename,))
    row = cur.fetchone()
    conn.close()
    return row[0] if row else None


def get_user_recordings(owner_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, owner_id, filename, title, share_token, created_at FROM recordings WHERE owner_id = ? ORDER BY id DESC",
        (owner_id,)
    )
    rows = cur.fetchall()
    conn.close()
    return rows


def get_recording_by_id(recording_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, owner_id, filename, title, share_token, created_at FROM recordings WHERE id = ?",
        (recording_id,)
    )
    row = cur.fetchone()
    conn.close()
    return row


def get_recording_by_share_token(share_token):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, owner_id, filename, title, share_token, created_at FROM recordings WHERE share_token = ?",
        (share_token,)
    )
    row = cur.fetchone()
    conn.close()
    return row


def rename_recording(recording_id, new_title):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "UPDATE recordings SET title = ? WHERE id = ?",
        (new_title, recording_id)
    )
    conn.commit()
    conn.close()


def delete_recording_record(recording_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM recordings WHERE id = ?", (recording_id,))
    conn.commit()
    conn.close()


# --- Blocked Words (Audio) Functions ---

def add_blocked_word(owner_id, word):
    clean_word = word.strip().lower()
    if not clean_word:
        return False
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id FROM blocked_words WHERE owner_id = ? AND word = ?", (owner_id, clean_word))
    if cur.fetchone() is None:
        cur.execute("INSERT INTO blocked_words (owner_id, word) VALUES (?, ?)", (owner_id, clean_word))
        conn.commit()
    conn.close()
    return True


def get_blocked_words(owner_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, word FROM blocked_words WHERE owner_id = ? ORDER BY id DESC", (owner_id,))
    rows = cur.fetchall()
    conn.close()
    return rows


def delete_blocked_word(word_id, owner_id=None):
    conn = get_connection()
    cur = conn.cursor()
    if owner_id is not None:
        cur.execute("DELETE FROM blocked_words WHERE id = ? AND owner_id = ?", (word_id, owner_id))
    else:
        cur.execute("DELETE FROM blocked_words WHERE id = ?", (word_id,))
    conn.commit()
    conn.close()


# --- Hidden Words (Camera Lens Blur) Functions ---

def add_hidden_word(owner_id, word):
    cleaned = " ".join((word or "").strip().lower().split())
    if not cleaned:
        return False
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT OR IGNORE INTO hidden_words (owner_id, word) VALUES (?, ?)",
            (owner_id, cleaned)
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def get_hidden_words(owner_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, word, created_at FROM hidden_words WHERE owner_id = ? ORDER BY id DESC",
        (owner_id,)
    )
    rows = cur.fetchall()
    conn.close()
    return rows


def delete_hidden_word(word_id, user_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "DELETE FROM hidden_words WHERE id = ? AND owner_id = ?",
        (word_id, user_id)
    )
    conn.commit()
    conn.close()


# --- Session Chat & GIF Functions ---

def add_chat_message(session_token, sender_name, sender_role="viewer", msg_type="text", message="", gif_url=""):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO chat_messages (session_token, sender_name, sender_role, msg_type, message, gif_url)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (session_token, sender_name, sender_role, msg_type, message, gif_url)
    )
    conn.commit()
    conn.close()


def get_chat_messages(session_token, after_id=0):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, sender_name, sender_role, msg_type, message, gif_url, created_at
        FROM chat_messages
        WHERE session_token = ? AND id > ?
        ORDER BY id ASC
        LIMIT 100
        """,
        (session_token, after_id)
    )
    rows = cur.fetchall()
    conn.close()
    return [
        {
            "id": r[0],
            "sender_name": r[1],
            "sender_role": r[2],
            "msg_type": r[3],
            "message": r[4],
            "gif_url": r[5],
            "created_at": str(r[6]),
        }
        for r in rows
    ]