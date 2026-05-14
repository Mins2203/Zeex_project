"""Frame source abstractions. Currently: RTSP via OpenCV/FFmpeg."""
from __future__ import annotations

import os
import threading
import time
from typing import Optional

import cv2

# Robust FFmpeg flags for RTSP over TCP with auto-reconnect.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|max_delay;500000|"
    "buffer_size;1048576|reconnect;1|reconnect_streamed;1|reconnect_delay_max;2",
)


class LatestFrameSlot:
    """Thread-safe single-frame slot: producer overwrites, consumer reads newest."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0

    def put(self, frame) -> None:
        with self._lock:
            self._frame = frame
            self._frame_id += 1

    def get_if_new(self, last_id: int):
        with self._lock:
            if self._frame is None or self._frame_id == last_id:
                return None, last_id
            return self._frame, self._frame_id


class RTSPSource:
    """Opens an RTSP URL in a background thread and exposes the latest frame.

    Designed for live streams: drops old frames, keeps only newest. If the
    stream drops, the capture loop will retry until stop() is called.
    """

    def __init__(self, url: str, name: str = ""):
        self.url = url
        self.name = name or url
        self.slot = LatestFrameSlot()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._status = "idle"
        self._last_error = ""

    @property
    def status(self) -> str:
        return self._status

    @property
    def last_error(self) -> str:
        return self._last_error

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.url)
        if cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
        return cap

    def _run(self) -> None:
        self._status = "connecting"
        fail = 0
        while not self._stop.is_set():
            cap = self._open()
            if not cap.isOpened():
                self._status = "error"
                self._last_error = f"Could not open {self.url}"
                if self._stop.wait(timeout=2.0):
                    return
                continue
            self._status = "running"
            self._last_error = ""
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    fail += 1
                    if fail > 200:
                        self._last_error = "Stream ended or repeatedly failed"
                        break
                    time.sleep(0.02)
                    continue
                fail = 0
                self.slot.put(frame)
            try:
                cap.release()
            except Exception:
                pass
            if self._stop.is_set():
                return
            self._status = "reconnecting"
            self._stop.wait(timeout=2.0)
        self._status = "stopped"

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"rtsp-{self.name}")
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self._status = "stopped"

    def latest(self, last_id: int):
        return self.slot.get_if_new(last_id)
