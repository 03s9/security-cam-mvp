"""Efeitos colaterais: som, clipe de vídeo (buffer circular em JPEG) e retenção."""
from __future__ import annotations

import subprocess
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import Config


class ClipRecorder:
    """Guarda os últimos pre_s segundos; ao disparar, junta mais post_s e grava .mp4."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.dir = Path(cfg.clips_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._buf: deque[tuple[float, bytes]] = deque()
        self._pending: tuple[str, float, list[tuple[float, bytes]]] | None = None

    def push(self, t: float, frame: np.ndarray) -> Path | None:
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return None
        item = (t, jpg.tobytes())
        self._buf.append(item)
        while self._buf and t - self._buf[0][0] > self.cfg.pre_s:
            self._buf.popleft()
        if self._pending:
            label, end_t, frames = self._pending
            frames.append(item)
            if t >= end_t:
                self._pending = None
                return self._write(label, frames)
        return None

    def trigger(self, label: str, t: float) -> bool:
        if self._pending:
            return False
        self._pending = (label, t + self.cfg.post_s, list(self._buf))
        return True

    def flush(self) -> Path | None:
        """Grava o clipe pendente (ex.: ao encerrar o vídeo ou o programa)."""
        if not self._pending:
            return None
        label, _, frames = self._pending
        self._pending = None
        return self._write(label, frames)

    def _write(self, label: str, frames: list[tuple[float, bytes]]) -> Path | None:
        if len(frames) < 2:
            return None
        span = frames[-1][0] - frames[0][0]
        fps = max(1.0, (len(frames) - 1) / span) if span > 0 else 15.0
        first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
        h, w = first.shape[:2]
        path = self.dir / f"{datetime.now():%Y%m%d_%H%M%S}_{label}.mp4"
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for _, jpg in frames:
            out.write(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR))
        out.release()
        return path


class Cooldown:
    def __init__(self, secs: float) -> None:
        self.secs = secs
        self._last: dict[str, float] = {}

    def ready(self, kind: str, t: float) -> bool:
        if kind in self._last and t - self._last[kind] < self.secs:
            return False
        self._last[kind] = t
        return True


class AlertLatch:
    """Mantém o alerta visível por hold_s depois que a condição acaba (um soco dura décimos de segundo)."""

    def __init__(self, hold_s: float) -> None:
        self.hold_s = hold_s
        self._kind: str | None = None
        self._until = 0.0

    def update(self, t: float, kind: str | None) -> str | None:
        if kind:
            self._kind, self._until = kind, t + self.hold_s
        return self._kind if t < self._until else None


def play_sound(path: str) -> None:
    subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def purge_old(clips_dir: str, days: int) -> int:
    cutoff = time.time() - days * 86400
    old = [p for p in Path(clips_dir).glob("*.mp4") if p.stat().st_mtime < cutoff]
    for p in old:
        p.unlink()
    return len(old)
