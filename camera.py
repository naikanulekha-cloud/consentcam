
import cv2
import os
import re
import time
import wave
import difflib
import threading
import datetime
import subprocess
import collections
import numpy as np
import sounddevice as sd
import imageio_ffmpeg

from text_blur_engine import MirroredTextBlurrer

try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

try:
    import pyvirtualcam
    VIRTUALCAM_AVAILABLE = True
except ImportError:
    VIRTUALCAM_AVAILABLE = False

class Camera:

    def __init__(self, face_engine, consented_faces, consented_names=None):
        self.camera = self._open_fast_camera()

        self.face_engine = face_engine
        self.consented_faces = consented_faces
        self.consented_names = consented_names if consented_names is not None else {}
        self.threshold = 0.363

        self.lock = threading.Lock()
        self.recording = False
        self.writer = None
        self.recording_file = None
        self.temp_video_file = None
        self.temp_audio_file = None
        self.record_fps = 15.0
        self.record_start_time = None
        self.frames_written = 0
        self.record_size = (640, 480)

        self.audio_chunks = []
        self.sample_rate = 16000

        self.active_blocked_words = []
        self.active_hidden_words = []
        self.censor_mode = "bleep"
        self.text_blur_enabled = True
        self.front_camera_mirrored = True
        self.text_blurrer = MirroredTextBlurrer(every_n_frames=35)

        # Live audio pipeline
        self._live_audio_running = True
        self._live_in_stream = None
        self._live_out_stream = None

        # Five-second audio lookahead
        self._delay_seconds = 5.0

        self._audio_ring = collections.deque()
        self._sentence_chunks = collections.deque()
        self._sentence_samples = 0
        self._last_voice_ts = 0.0
        self._censored_until_ts = 0.0
        self._ring_samples = 0
        self._ring_lock = threading.Lock()

        self._bleep_remaining = 0
        self._bleep_phase = 0.0
        self._live_censor_active = False

        # Video processing
        self._running = True
        self._raw_frame = None
        self._raw_lock = threading.Lock()
        self._video_ring = collections.deque(maxlen=200)
        self._video_ring_lock = threading.Lock()
        self._latest_jpeg = None
        self._jpeg_lock = threading.Lock()
        self._cached_face_boxes = []

        # Virtual camera
        self.virtual_cam = None
        self.virtual_cam_size = None
        self.virtual_cam_failed = False
        self._latest_vcam_frame = None
        self._vcam_lock = threading.Lock()

        self.whisper_model = None
        self._whisper_lock = threading.Lock()

        self._load_whisper_async()
        self._start_live_audio_pipeline()

        threading.Thread(target=self._raw_capture_worker, daemon=True).start()
        threading.Thread(target=self._process_video_worker, daemon=True).start()
        threading.Thread(target=self._av_sync_release_worker, daemon=True).start()
        threading.Thread(target=self._virtual_cam_worker, daemon=True).start()

    @staticmethod
    def _open_fast_camera():
        cap = cv2.VideoCapture(0)

        if not cap.isOpened() and os.name == "nt":
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        return cap

    @staticmethod
    def _solid_privacy_blur(region):
        rh, rw = region.shape[:2]

        if rh <= 0 or rw <= 0:
            return region

        tiny = cv2.resize(region, (7, 7), interpolation=cv2.INTER_AREA)
        mosaic = cv2.resize(tiny, (rw, rh), interpolation=cv2.INTER_NEAREST)

        return cv2.blur(mosaic, (19, 19))

    # --------------------------------------------------
    # VIDEO CAPTURE
    # --------------------------------------------------

    def _raw_capture_worker(self):
        fail_count = 0

        while self._running:

            if self.camera is None or not self.camera.isOpened():
                time.sleep(0.05)
                continue

            success, frame = self.camera.read()

            if not success or frame is None:
                fail_count += 1
                time.sleep(0.02)

                if fail_count >= 30:
                    try:
                        self.camera.release()
                        self.camera = self._open_fast_camera()
                    except Exception:
                        pass

                    fail_count = 0

                continue

            fail_count = 0

            with self._raw_lock:
                self._raw_frame = (time.time(), frame)

    def _process_video_worker(self):
        frame_idx = 0

        while self._running:

            with self._raw_lock:
                item = self._raw_frame
                self._raw_frame = None

            if item is None:
                time.sleep(0.005)
                continue

            capture_ts, raw = item
            frame = raw.copy()
            frame_idx += 1

            try:
                with self.lock:
                    hidden_words_snapshot = list(self.active_hidden_words)
                    text_blur_on = self.text_blur_enabled
                    mirrored_on = self.front_camera_mirrored
                    consented_snapshot = list(self.consented_faces.items())

                if text_blur_on and hidden_words_snapshot:
                    frame = self.text_blurrer.apply_blur(
                        frame,
                        blocked_words=hidden_words_snapshot,
                        mirrored=mirrored_on,
                        enabled=text_blur_on
                    )

                if frame_idx % 2 == 1 or not self._cached_face_boxes:

                    faces = self.face_engine.get_faces(frame)
                    has_consented = len(consented_snapshot) > 0
                    new_boxes = []

                    for face in faces:

                        x, y, w, h = face[:4].astype(int)

                        pad_x = int(w * 0.12)
                        pad_y = int(h * 0.12)

                        x = max(0, x - pad_x)
                        y = max(0, y - pad_y)

                        w = min(w + 2 * pad_x, frame.shape[1] - x)
                        h = min(h + 2 * pad_y, frame.shape[0] - y)

                        matched = False

                        if has_consented:
                            try:
                                live_feature = self.face_engine.get_feature_from_face(
                                    frame, face
                                )
                            except Exception:
                                live_feature = None

                            if live_feature is not None:
                                for token, saved_feature in consented_snapshot:
                                    try:
                                        score = self.face_engine.compare(
                                            live_feature, saved_feature
                                        )

                                        if score >= self.threshold:
                                            matched = True
                                            break
                                    except Exception:
                                        continue

                        new_boxes.append((x, y, w, h, matched))

                    self._cached_face_boxes = new_boxes

                for x, y, w, h, matched in self._cached_face_boxes:

                    if matched:
                        cv2.rectangle(
                            frame,
                            (x, y),
                            (x + w, y + h),
                            (0, 255, 0),
                            2
                        )

                    else:
                        face_area = frame[y:y + h, x:x + w]

                        if face_area.size > 0:
                            frame[y:y + h, x:x + w] = self._solid_privacy_blur(
                                face_area
                            )

                        cv2.rectangle(
                            frame,
                            (x, y),
                            (x + w, y + h),
                            (0, 0, 255),
                            2
                        )

                ok, buf = cv2.imencode(
                    ".jpg",
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 78]
                )

                if ok:
                    with self._jpeg_lock:
                        self._latest_jpeg = buf.tobytes()

                with self._video_ring_lock:
                    self._video_ring.append((capture_ts, frame))

            except Exception as e:
                print("[FRAME LOOP ERROR]", e)

    def _av_sync_release_worker(self):

        while self._running:

            now = time.time()
            synced_frame = None

            with self._video_ring_lock:
                while (
                    self._video_ring
                    and now - self._video_ring[0][0] >= self._delay_seconds
                ):
                    _, synced_frame = self._video_ring.popleft()

            if synced_frame is not None:

                with self._vcam_lock:
                    self._latest_vcam_frame = synced_frame

                with self.lock:

                    if self.recording and self.writer is not None:

                        rec_frame = synced_frame.copy()

                        if self.active_blocked_words:
                            cv2.putText(
                                rec_frame,
                                f"LIVE AUDIO FILTER: {len(self.active_blocked_words)} BLOCKED",
                                (12, 28),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (250, 139, 167),
                                2
                            )

                        elapsed = time.time() - self.record_start_time

                        target_frames = max(
                            1,
                            int(elapsed * self.record_fps)
                        )

                        if (
                            rec_frame.shape[1],
                            rec_frame.shape[0]
                        ) != self.record_size:
                            rec_frame = cv2.resize(
                                rec_frame,
                                self.record_size
                            )

                        while self.frames_written < target_frames:
                            self.writer.write(rec_frame)
                            self.frames_written += 1

            else:
                time.sleep(0.01)

    # --------------------------------------------------
    # VIRTUAL CAMERA
    # --------------------------------------------------

    def _ensure_virtual_cam(self, width, height):

        if not VIRTUALCAM_AVAILABLE or self.virtual_cam_failed:
            return None

        if (
            self.virtual_cam is not None
            and self.virtual_cam_size == (width, height)
        ):
            return self.virtual_cam

        if self.virtual_cam is not None:
            try:
                self.virtual_cam.close()
            except Exception:
                pass

            self.virtual_cam = None

        try:
            self.virtual_cam = pyvirtualcam.Camera(
                width=width,
                height=height,
                fps=25,
                fmt=pyvirtualcam.PixelFormat.BGR
            )

            self.virtual_cam_size = (width, height)

            print(
                f"[VIRTUAL CAM] Streaming live to: "
                f"{self.virtual_cam.device} ({width}x{height})"
            )

            return self.virtual_cam

        except Exception as e:
            self.virtual_cam_failed = True
            print("[VIRTUAL CAM] Unavailable:", e)
            return None

    def _virtual_cam_worker(self):

        while self._running:

            frame_to_send = None

            with self._vcam_lock:
                if self._latest_vcam_frame is not None:
                    frame_to_send = self._latest_vcam_frame
                    self._latest_vcam_frame = None

            if frame_to_send is not None:

                h, w = frame_to_send.shape[:2]
                vcam = self._ensure_virtual_cam(w, h)

                if vcam is not None:
                    try:
                        vcam.send(frame_to_send)
                    except Exception:
                        pass

            else:
                time.sleep(0.01)

    # --------------------------------------------------
    # WHISPER
    # --------------------------------------------------

    def _load_whisper_async(self):

        if not WHISPER_AVAILABLE:
            print("[AUDIO FILTER] faster-whisper not installed.")
            return

        def _loader():
            try:
                print("[AUDIO FILTER] Loading Whisper base.en...")

                self.whisper_model = WhisperModel(
                    "base.en",
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=4
                )

                print("[AUDIO FILTER] Whisper ready for live censoring.")

            except Exception as e:
                print("[AUDIO FILTER ERROR]", e)

        threading.Thread(target=_loader, daemon=True).start()

    @staticmethod
    def _clean_token(text):
        return re.sub(
            r"[^a-z0-9\s]",
            "",
            text.lower()
        ).strip()

    @staticmethod
    def _is_word_match(spoken_word, target_phrase):

        if not spoken_word or not target_phrase:
            return False

        if spoken_word == target_phrase:
            return True

        if len(target_phrase) >= 3 and (
            spoken_word.startswith(target_phrase)
            or target_phrase in spoken_word
        ):
            return True

        if len(target_phrase) >= 4:
            return (
                difflib.SequenceMatcher(
                    None,
                    spoken_word,
                    target_phrase
                ).ratio() >= 0.78
            )

        return False

    @staticmethod
    def _expand_number_variants(phrase):

        digit_to_word = {
            "0": "zero", "1": "one", "2": "two",
            "3": "three", "4": "four", "5": "five",
            "6": "six", "7": "seven", "8": "eight",
            "9": "nine"
        }

        word_to_digit = {
            v: k for k, v in digit_to_word.items()
        }

        variants = {phrase}
        tokens = phrase.split()

        as_digits = [
            word_to_digit.get(t, t)
            for t in tokens
        ]

        variants.add(" ".join(as_digits))
        variants.add("".join(as_digits))

        expanded_words = []

        for t in tokens:
            if t.isdigit():
                expanded_words.extend(
                    digit_to_word[ch] for ch in t
                )
            else:
                expanded_words.append(t)

        variants.add(" ".join(expanded_words))

        return [v for v in variants if v]

    def _get_compiled_blocked_phrases(self):

        with self.lock:
            raw_list = list(self.active_blocked_words)

        raw_phrases = [
            self._clean_token(w)
            for w in raw_list
            if self._clean_token(w)
        ]

        clean_phrases = []

        for phrase in raw_phrases:
            for variant in self._expand_number_variants(phrase):
                if variant not in clean_phrases:
                    clean_phrases.append(variant)

        return clean_phrases

    @staticmethod
    def _find_vb_cable_output_device():

        try:
            devices = sd.query_devices()

            for idx, dev in enumerate(devices):

                name = dev.get("name", "").lower()

                if (
                    dev.get("max_output_channels", 0) > 0
                    and "cable input" in name
                    and "16ch" not in name
                ):
                    return idx, dev["name"]

        except Exception:
            pass

        return None, None

    # --------------------------------------------------
    # LIVE AUDIO INPUT
    # --------------------------------------------------

    def _live_in_callback(self, indata, frames, time_info, status):

        mono = (
            indata[:, 0].copy()
            if indata.ndim > 1
            else indata.flatten().copy()
        )

        now = time.time()

        chunk_rms = float(
            np.sqrt(np.mean(mono.astype(np.float32) ** 2))
        )

        with self._ring_lock:

            # Timestamp represents the START of this chunk.
            self._audio_ring.append((now, mono))
            self._ring_samples += len(mono)

            if chunk_rms >= 80.0:
                self._last_voice_ts = now

            if self._sentence_samples > 0 or chunk_rms >= 80.0:

                self._sentence_chunks.append((now, mono))
                self._sentence_samples += len(mono)

                max_sentence_samples = int(
                    3.5 * self.sample_rate
                )

                while (
                    self._sentence_samples > max_sentence_samples
                    and self._sentence_chunks
                ):
                    _, old = self._sentence_chunks.popleft()
                    self._sentence_samples -= len(old)

                if (
                    self._last_voice_ts > 0
                    and now - self._last_voice_ts > 0.85
                ):
                    self._sentence_chunks.clear()
                    self._sentence_samples = 0

    # --------------------------------------------------
    # LIVE AUDIO CENSOR
    # --------------------------------------------------

    def _censor_ring_window(self, start_ts, end_ts):

        if end_ts <= start_ts:
            return

        sr = float(self.sample_rate)

        for idx, (chunk_ts, chunk) in enumerate(self._audio_ring):

            if len(chunk) == 0:
                continue

            chunk_start = chunk_ts
            chunk_end = chunk_ts + len(chunk) / sr

            overlap_start = max(start_ts, chunk_start)
            overlap_end = min(end_ts, chunk_end)

            if overlap_end <= overlap_start:
                continue

            first = max(
                0,
                int((overlap_start - chunk_start) * sr)
            )

            last = min(
                len(chunk),
                int((overlap_end - chunk_start) * sr)
            )

            if last <= first:
                continue

            result = chunk.copy()
            count = last - first

            if self.censor_mode == "bleep":

                t = (
                    np.arange(count, dtype=np.float32)
                    + self._bleep_phase
                ) / sr

                beep = (
                    np.sin(2.0 * np.pi * 1000.0 * t)
                    * 5000.0
                )

                fade = min(160, count // 4)

                if fade > 0:
                    envelope = np.ones(
                        count,
                        dtype=np.float32
                    )

                    envelope[:fade] = np.linspace(
                        0.0, 1.0, fade
                    )

                    envelope[-fade:] = np.linspace(
                        1.0, 0.0, fade
                    )

                    beep *= envelope

                result[first:last] = beep.astype(np.int16)

                self._bleep_phase = (
                    self._bleep_phase + count
                ) % int(self.sample_rate)

            else:
                result[first:last] = 0

            self._audio_ring[idx] = (chunk_ts, result)

    def _live_out_callback(self, outdata, frames, time_info, status):

        base_frames = frames // 3

        target_delay_samples = int(
            self._delay_seconds * self.sample_rate
        )

        # Extra retention protects audio while Whisper is processing.
        max_buffer_samples = (
            target_delay_samples
            + int(3.0 * self.sample_rate)
        )

        out_chunk = np.zeros(
            base_frames,
            dtype=np.int16
        )

        with self._ring_lock:

            while (
                self._ring_samples > max_buffer_samples
                and self._audio_ring
            ):
                _, dropped = self._audio_ring.popleft()
                self._ring_samples -= len(dropped)

            if (
                self._ring_samples
                >= target_delay_samples + base_frames
            ):

                needed = base_frames
                write_pos = 0

                while needed > 0 and self._audio_ring:

                    ts, head = self._audio_ring[0]

                    take = min(needed, len(head))

                    out_chunk[
                        write_pos:write_pos + take
                    ] = head[:take]

                    write_pos += take
                    needed -= take
                    self._ring_samples -= take

                    if take == len(head):
                        self._audio_ring.popleft()

                    else:
                        # Keep the timestamp correct after partial consumption.
                        new_ts = ts + (
                            take / float(self.sample_rate)
                        )

                        self._audio_ring[0] = (
                            new_ts,
                            head[take:]
                        )

            if self._bleep_remaining > 0:

                bleep_len = min(
                    base_frames,
                    self._bleep_remaining
                )

                self._bleep_remaining -= bleep_len

                if self.censor_mode == "bleep":

                    t = (
                        np.arange(bleep_len)
                        + self._bleep_phase
                    ) / float(self.sample_rate)

                    self._bleep_phase = (
                        self._bleep_phase + bleep_len
                    ) % self.sample_rate

                    beep = (
                        np.sin(2.0 * np.pi * 1000.0 * t)
                        * 5000.0
                    )

                    out_chunk[:bleep_len] = beep.astype(
                        np.int16
                    )

                else:
                    out_chunk[:bleep_len] = 0

        if self.recording:
            self.audio_chunks.append(
                out_chunk.reshape(-1, 1).copy()
            )

        upsampled = np.repeat(out_chunk, 3)

        if len(upsampled) < frames:
            upsampled = np.pad(
                upsampled,
                (0, frames - len(upsampled))
            )

        outdata[:, 0] = upsampled[:frames]

        if outdata.shape[1] > 1:
            outdata[:, 1] = upsampled[:frames]

    # --------------------------------------------------
    # LIVE WHISPER WORKER
    # --------------------------------------------------

    def _live_whisper_worker(self):

        last_logged = ""
        last_scanned_samples = 0
        last_scan_time = 0.0

        while self._live_audio_running:

            phrases = self._get_compiled_blocked_phrases()

            if not phrases or self.whisper_model is None:
                time.sleep(0.08)
                continue

            now = time.time()

            # Prevent excessive repeated Whisper scans.
            if now - last_scan_time < 0.35:
                time.sleep(0.03)
                continue

            with self._ring_lock:

                if self._sentence_samples < int(
                    0.40 * self.sample_rate
                ):
                    buf = None
                    last_scanned_samples = 0

                elif self._sentence_samples == last_scanned_samples:
                    buf = None

                else:
                    chunks = list(self._sentence_chunks)

                    if not chunks:
                        buf = None

                    else:
                        last_scanned_samples = self._sentence_samples

                        buf = np.concatenate([
                            chunk for _, chunk in chunks
                        ])

                        capture_start_ts = chunks[0][0]

                        buf_duration = (
                            len(buf) / float(self.sample_rate)
                        )

            if buf is None:
                time.sleep(0.04)
                continue

            last_scan_time = time.time()

            try:

                raw_f32 = buf.astype(
                    np.float32
                ) / 32768.0

                peak = float(
                    np.max(np.abs(raw_f32))
                )

                if peak > 0.03:
                    gain = min(2.5, 0.88 / peak)

                    audio_f32 = np.clip(
                        raw_f32 * gain,
                        -1.0,
                        1.0
                    )
                else:
                    audio_f32 = raw_f32

                prompt_hint = ", ".join(phrases[:15])

                with self._whisper_lock:

                    segments, _ = self.whisper_model.transcribe(
                        audio_f32,
                        beam_size=2,
                        language="en",
                        initial_prompt=prompt_hint,
                        word_timestamps=True,
                        vad_filter=False,
                        no_speech_threshold=0.75,
                        condition_on_previous_text=False,
                        temperature=0
                    )

                    segments = list(segments)

                all_words = []
                full_parts = []

                for seg in segments:

                    full_parts.append(seg.text)

                    if seg.words:
                        for word in seg.words:
                            all_words.append((
                                self._clean_token(word.word),
                                word.start,
                                word.end
                            ))

                sentence_text = self._clean_token(
                    " ".join(full_parts)
                )

                if (
                    sentence_text
                    and sentence_text != last_logged
                ):
                    print(
                        f"[SENTENCE] '{sentence_text}' "
                        f"| Blocked: {phrases}"
                    )

                    last_logged = sentence_text

                if not sentence_text:
                    continue

                true_start_ts = capture_start_ts

                for word_text, word_start, word_end in all_words:

                    if not word_text:
                        continue

                    for phrase in phrases:

                        # Live single-word matching.
                        # Multi-word phrase matching is handled in saved scan.
                        target_words = phrase.split()

                        if len(target_words) != 1:
                            continue

                        if not self._is_word_match(
                            word_text,
                            target_words[0]
                        ):
                            continue

                        word_start_ts = (
                            true_start_ts
                            + max(0.0, word_start - 0.15)
                        )

                        word_end_ts = (
                            true_start_ts
                            + min(buf_duration, word_end + 0.15)
                        )

                        if word_end_ts <= self._censored_until_ts:
                            continue

                        print(
                            f"[BLEEP] >>> '{phrase}' "
                            f"in '{sentence_text}' "
                            f"({word_end - word_start:.2f}s) <<<"
                        )

                        with self._ring_lock:
                            self._censor_ring_window(
                                word_start_ts,
                                word_end_ts
                            )

                        self._censored_until_ts = word_end_ts
                        break

            except Exception as e:
                print("[LIVE AUDIO CENSOR ERROR]", e)

            time.sleep(0.04)

    # --------------------------------------------------
    # AUDIO PIPELINE
    # --------------------------------------------------

    def _start_live_audio_pipeline(self):

        try:
            in_info = sd.query_devices(kind="input")
            in_idx = in_info["index"]

            out_idx, out_name = (
                self._find_vb_cable_output_device()
            )

            self._live_in_stream = sd.InputStream(
                device=in_idx,
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=1024,
                callback=self._live_in_callback
            )

            self._live_in_stream.start()

            if out_idx is not None:

                self._live_out_stream = sd.OutputStream(
                    device=out_idx,
                    samplerate=48000,
                    channels=2,
                    dtype="int16",
                    blocksize=3072,
                    callback=self._live_out_callback
                )

                self._live_out_stream.start()

                self._live_censor_active = True

                print(
                    f"[LIVE AUDIO] Mic #{in_info['name']} "
                    f"-> LIVE CENSOR (48kHz) -> {out_name}"
                )

            else:

                self._live_out_stream = sd.OutputStream(
                    samplerate=48000,
                    channels=2,
                    dtype="int16",
                    blocksize=3072,
                    callback=lambda outdata, frames, t, s:
                        self._silent_drain_callback(outdata, frames)
                )

                self._live_out_stream.start()

                print("[LIVE AUDIO] VB-Cable not detected")

            threading.Thread(
                target=self._live_whisper_worker,
                daemon=True
            ).start()

        except Exception as e:
            print("[LIVE AUDIO INIT ERROR]", e)

    def _silent_drain_callback(self, outdata, frames):

        temp = np.zeros(
            (frames, 2),
            dtype=np.int16
        )

        self._live_out_callback(
            temp,
            frames,
            None,
            None
        )

        outdata.fill(0)

    # --------------------------------------------------
    # SAVED RECORDING AUDIO CENSOR
    # --------------------------------------------------

    def _censor_recorded_audio(
        self,
        audio_data,
        blocked_words,
        censor_mode="bleep"
    ):

        if audio_data is None or len(audio_data) == 0:
            return audio_data

        if self.whisper_model is None:
            print(
                "[SAVED AUDIO FILTER] Whisper is not ready; "
                "keeping live-filtered audio."
            )
            return audio_data

        phrases = []

        for item in (blocked_words or []):

            cleaned = self._clean_token(str(item))

            if cleaned:
                for variant in self._expand_number_variants(cleaned):
                    if variant not in phrases:
                        phrases.append(variant)

        if not phrases:
            return audio_data

        original_shape = audio_data.shape

        mono = np.asarray(
            audio_data,
            dtype=np.int16
        ).reshape(-1)

        if mono.size == 0:
            return audio_data

        audio_f32 = mono.astype(
            np.float32
        ) / 32768.0

        peak = float(
            np.max(np.abs(audio_f32))
        )

        if peak > 0.03:
            gain = min(2.5, 0.88 / peak)

            audio_f32 = np.clip(
                audio_f32 * gain,
                -1.0,
                1.0
            )

        try:

            prompt_hint = ", ".join(phrases[:20])

            with self._whisper_lock:

                segments, _ = self.whisper_model.transcribe(
                    audio_f32,
                    beam_size=3,
                    best_of=3,
                    language="en",
                    initial_prompt=prompt_hint,
                    word_timestamps=True,
                    vad_filter=False,
                    condition_on_previous_text=False,
                    temperature=0
                )

                segments = list(segments)

            detected = []

            for segment in segments:

                words = list(segment.words or [])

                cleaned_words = [
                    self._clean_token(word.word)
                    for word in words
                ]

                for phrase in phrases:

                    target = phrase.split()

                    if not target:
                        continue

                    if len(target) == 1:

                        for idx, word in enumerate(cleaned_words):

                            if self._is_word_match(
                                word,
                                target[0]
                            ):
                                detected.append((
                                    words[idx].start,
                                    words[idx].end,
                                    phrase
                                ))

                    else:

                        limit = len(target)

                        for idx in range(
                            0,
                            len(cleaned_words) - limit + 1
                        ):

                            candidate = cleaned_words[
                                idx:idx + limit
                            ]

                            if candidate == target:
                                detected.append((
                                    words[idx].start,
                                    words[idx + limit - 1].end,
                                    phrase
                                ))

            if not detected:
                print(
                    "[SAVED AUDIO FILTER] Second scan complete; "
                    "no additional blocked words found."
                )
                return audio_data

            intervals = []

            total_duration = (
                len(mono) / float(self.sample_rate)
            )

            for start, end, phrase in sorted(
                detected,
                key=lambda item: item[0]
            ):

                start = max(0.0, float(start) - 0.08)
                end = min(
                    total_duration,
                    float(end) + 0.12
                )

                if end <= start:
                    continue

                if intervals and start <= intervals[-1][1]:

                    intervals[-1] = (
                        intervals[-1][0],
                        max(intervals[-1][1], end),
                        intervals[-1][2] + [phrase]
                    )

                else:
                    intervals.append((
                        start,
                        end,
                        [phrase]
                    ))

            result = mono.copy()

            for start, end, matched_phrases in intervals:

                first = max(
                    0,
                    int(start * self.sample_rate)
                )

                last = min(
                    len(result),
                    int(end * self.sample_rate)
                )

                count = last - first

                if count <= 0:
                    continue

                if censor_mode == "bleep":

                    t = (
                        np.arange(count, dtype=np.float32)
                        / float(self.sample_rate)
                    )

                    envelope = np.ones(
                        count,
                        dtype=np.float32
                    )

                    fade = min(240, count // 4)

                    if fade > 0:
                        envelope[:fade] = np.linspace(
                            0.0, 1.0, fade
                        )

                        envelope[-fade:] = np.linspace(
                            1.0, 0.0, fade
                        )

                    result[first:last] = (
                        np.sin(
                            2.0 * np.pi * 1000.0 * t
                        ) * 5000.0 * envelope
                    ).astype(np.int16)

                else:
                    result[first:last] = 0

                print(
                    f"[SAVED AUDIO BLEEEP] "
                    f"{', '.join(matched_phrases)} "
                    f"at {start:.2f}-{end:.2f}s"
                )

            return result.reshape(original_shape)

        except Exception as e:
            print("[SAVED AUDIO FILTER ERROR]", e)
            return audio_data

    # --------------------------------------------------
    # RECORDING
    # --------------------------------------------------

    def start_recording(
        self,
        blocked_words=None,
        censor_mode="bleep"
    ):

        with self.lock:

            if self.recording:
                return True, self.recording_file

            if blocked_words is not None:
                self.active_blocked_words = list(blocked_words)

            self.censor_mode = censor_mode or "bleep"

            os.makedirs("recordings", exist_ok=True)

            width = (
                (int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640)
                // 2
            ) * 2

            height = (
                (int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480)
                // 2
            ) * 2

            self.record_size = (width, height)

            timestamp = datetime.datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            self.recording_file = (
                f"recordings/consentcam_{timestamp}.mp4"
            )

            self.temp_video_file = (
                f"recordings/_temp_vid_{timestamp}.avi"
            )

            self.temp_audio_file = (
                f"recordings/_temp_aud_{timestamp}.wav"
            )

            fourcc = cv2.VideoWriter_fourcc(*"MJPG")

            self.writer = cv2.VideoWriter(
                self.temp_video_file,
                fourcc,
                self.record_fps,
                self.record_size
            )

            if not self.writer.isOpened():
                print("[VIDEO ERROR] cv2.VideoWriter failed to open!")
                self.writer = None
                return False, None

            self.audio_chunks = []
            self.recording = True
            self.record_start_time = time.time()
            self.frames_written = 0

            print(
                f"[VIDEO] Recording started -> "
                f"{self.recording_file}"
            )

            return True, self.recording_file

    def stop_recording(self):

        with self.lock:

            if not self.recording and self.writer is None:
                return self.recording_file

            self.recording = False

            final_file = self.recording_file
            temp_vid = self.temp_video_file
            temp_aud = self.temp_audio_file

            written = self.frames_written

            blocked_words_for_save = list(
                self.active_blocked_words
            )

            censor_mode_for_save = self.censor_mode
            chunks_for_save = list(self.audio_chunks)

            if self.writer is not None:

                try:
                    self.writer.release()
                except Exception as e:
                    print("[VIDEO CLOSE ERROR]", e)

                self.writer = None

            print(
                f"[VIDEO] Stopped. Frames written: {written}"
            )

            has_audio = False
            audio_data = None

            if chunks_for_save:

                try:

                    audio_data = np.concatenate(
                        chunks_for_save,
                        axis=0
                    )

                    print(
                        "[SAVED AUDIO FILTER] "
                        "Scanning complete recording for missed blocked words..."
                    )

                    audio_data = self._censor_recorded_audio(
                        audio_data,
                        blocked_words_for_save,
                        censor_mode_for_save
                    )

                    with wave.open(temp_aud, "wb") as wf:

                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(self.sample_rate)

                        wf.writeframes(
                            audio_data.astype(
                                np.int16
                            ).tobytes()
                        )

                    has_audio = os.path.exists(temp_aud)

                    print(
                        f"[AUDIO] Saved live-censored audio "
                        f"({len(audio_data) / self.sample_rate:.1f}s)"
                    )

                except Exception as e:
                    print("[WAV WRITE ERROR]", e)

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

            if (
                temp_vid
                and os.path.exists(temp_vid)
                and os.path.getsize(temp_vid) > 0
            ):

                if has_audio and audio_data is not None:

                    cmd = [
                        ffmpeg_exe,
                        "-y",
                        "-i", temp_vid,
                        "-i", temp_aud,
                        "-c:v", "libx264",
                        "-profile:v", "main",
                        "-level", "3.1",
                        "-pix_fmt", "yuv420p",
                        "-c:a", "aac",
                        "-b:a", "128k",
                        "-ar", str(self.sample_rate),
                        "-ac", "1",
                        "-movflags", "+faststart",
                        "-shortest",
                        final_file
                    ]

                else:

                    cmd = [
                        ffmpeg_exe,
                        "-y",
                        "-i", temp_vid,
                        "-c:v", "libx264",
                        "-profile:v", "main",
                        "-level", "3.1",
                        "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart",
                        final_file
                    ]

                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True
                )

                if (
                    res.returncode == 0
                    and os.path.exists(final_file)
                ):
                    print(
                        "[VIDEO] Saved playable MP4:",
                        final_file
                    )
                else:
                    print("[FFMPEG ERROR]", res.stderr)

                for tmp in (temp_vid, temp_aud):

                    if tmp and os.path.exists(tmp):
                        try:
                            os.remove(tmp)
                        except OSError:
                            pass

            return final_file

    # --------------------------------------------------
    # FRAME STREAM
    # --------------------------------------------------

    def generate_frames(self):

        last_sent = None

        while self._running:

            with self._jpeg_lock:
                jpg = self._latest_jpeg

            if jpg is None or jpg is last_sent:
                time.sleep(0.01)
                continue

            last_sent = jpg

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + jpg
                + b"\r\n"
            )

    # --------------------------------------------------
    # RELEASE
    # --------------------------------------------------

    def release(self):

        self._running = False
        self._live_audio_running = False

        self.stop_recording()

        for stream in (
            self._live_in_stream,
            self._live_out_stream
        ):

            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass

        if self.virtual_cam is not None:

            try:
                self.virtual_cam.close()
            except Exception:
                pass

            self.virtual_cam = None

        if self.camera is not None:
            self.camera.release()