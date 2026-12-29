import cv2
import time
import threading
import numpy as np
from difflib import SequenceMatcher

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False


class MirroredTextBlurrer:
    def __init__(self, every_n_frames=10, box_ttl_sec=1.5):
        self.every_n_frames = every_n_frames
        self.box_ttl_sec = box_ttl_sec
        self.reader = None
        self.ready = False
        self.model_ready = False

        self._lock = threading.Lock()
        self._latest_frame = None
        self._blocked_words = []
        self._mirrored = True
        self._enabled = True

        self._cached_boxes = []
        self._last_detect_time = 0.0
        self._running = True

        if EASYOCR_AVAILABLE:
            threading.Thread(target=self._init_and_worker, daemon=True).start()
        else:
            print("[TEXT_BLUR] easyocr not installed.")

    def _init_and_worker(self):
        try:
            print("[TEXT_BLUR] Loading EasyOCR English model...")
            self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            self.ready = True
            self.model_ready = True
            print("[TEXT_BLUR] EasyOCR model READY! (Background non-blocking mode)")
        except Exception as e:
            print("[TEXT_BLUR ERROR]", e)
            return

        while self._running:
            with self._lock:
                frame = self._latest_frame.copy() if self._latest_frame is not None else None
                self._latest_frame = None
                words = list(self._blocked_words)
                mirrored = self._mirrored
                enabled = self._enabled

            if not enabled or not words or frame is None:
                time.sleep(0.03)
                continue

            try:
                boxes = self._detect_boxes(frame, words, mirrored)
                with self._lock:
                    self._cached_boxes = boxes
                    self._last_detect_time = time.time()
            except Exception as e:
                print("[TEXT_BLUR SCAN ERROR]", e)

            time.sleep(0.05)

    @staticmethod
    def _clean(text):
        return "".join(ch for ch in text.lower() if ch.isalnum())

    @classmethod
    def _is_match(cls, detected_text, blocked_words):
        cleaned = cls._clean(detected_text)
        if not cleaned:
            return False

        for raw_word in blocked_words:
            target = cls._clean(raw_word)
            if not target:
                continue

            if target in cleaned:
                return True

            # Sliding-window fuzzy match for faint/handwritten text (e.g. NaUJa -> anu)
            t_len = len(target)
            if len(cleaned) >= t_len:
                for i in range(len(cleaned) - t_len + 1):
                    sub = cleaned[i:i + t_len]
                    if SequenceMatcher(None, sub, target).ratio() >= 0.72:
                        return True
            elif SequenceMatcher(None, cleaned, target).ratio() >= 0.72:
                return True

        return False

    def _detect_boxes(self, frame, blocked_words, mirrored):
        h, w = frame.shape[:2]
        # Downscale slightly for 2x faster OCR on CPU while keeping text readable
        scale = 0.75 if w > 480 else 1.0
        if scale < 1.0:
            scan_img = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            scan_img = frame

        inv_scale = 1.0 / scale
        matched_boxes = []

        passes = [scan_img]
        if mirrored:
            passes.append(cv2.flip(scan_img, 1))

        for pass_idx, img in enumerate(passes):
            results = self.reader.readtext(img, detail=1, paragraph=False)
            for (bbox, text, conf) in results:
                if conf < 0.25:
                    continue
                if self._is_match(text, blocked_words):
                    xs = [int(pt[0] * inv_scale) for pt in bbox]
                    ys = [int(pt[1] * inv_scale) for pt in bbox]
                    x1, x2 = max(0, min(xs) - 10), min(w, max(xs) + 10)
                    y1, y2 = max(0, min(ys) - 10), min(h, max(ys) + 10)

                    if pass_idx == 1:
                        # Un-mirror coordinates back to original frame space
                        x1, x2 = max(0, w - x2), min(w, w - x1)

                    if x2 > x1 and y2 > y1:
                        matched_boxes.append((x1, y1, x2, y2))

        return matched_boxes

    @staticmethod
    def _opaque_blur(region):
        rh, rw = region.shape[:2]
        if rh <= 0 or rw <= 0:
            return region
        tiny = cv2.resize(region, (6, 6), interpolation=cv2.INTER_AREA)
        mosaic = cv2.resize(tiny, (rw, rh), interpolation=cv2.INTER_NEAREST)
        return cv2.blur(mosaic, (15, 15))

    def apply_blur(self, frame, blocked_words, mirrored=True, enabled=True):
        if not enabled or not blocked_words:
            with self._lock:
                self._blocked_words = []
                self._cached_boxes = []
            return frame

        with self._lock:
            self._blocked_words = list(blocked_words)
            self._mirrored = mirrored
            self._enabled = enabled
            if self._latest_frame is None:
                self._latest_frame = frame.copy()

            boxes = list(self._cached_boxes) if (time.time() - self._last_detect_time) <= self.box_ttl_sec else []

        for (x1, y1, x2, y2) in boxes:
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                frame[y1:y2, x1:x2] = self._opaque_blur(roi)

        return frame