"""Regras puras (sem câmera, sem modelo). Entradas são arrays numpy."""
from __future__ import annotations

from collections import deque

import numpy as np

from .config import Config

# índices de keypoints COCO (YOLO-Pose): arrays (17, 3) com x, y, conf
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 0, 5, 6, 7, 8, 9, 10, 11, 12
ARM = {L_WR: (L_SH, L_EL), R_WR: (R_SH, R_EL)}  # pulso -> (ombro, cotovelo)
NEUTRAL_ARM = 0.8  # fator quando ombro/cotovelo não aparecem: não zera o score
MIN_CONF = 0.3
MAX_DT = 0.5  # acima disso o frame anterior é velho demais para velocidade

OK, ATENCAO, ALARME = "ok", "atencao", "ALARME"

# MediaPipe Face Mesh, ordem p1..p6 do EAR
LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
ANGER_SHAPES = (
    "browDownLeft", "browDownRight", "noseSneerLeft", "noseSneerRight",
    "mouthFrownLeft", "mouthFrownRight",
)


def ear(eye: np.ndarray) -> float:
    """Eye Aspect Ratio de 6 pontos (6, 2) em pixels."""
    vertical = np.linalg.norm(eye[1] - eye[5]) + np.linalg.norm(eye[2] - eye[4])
    horizontal = np.linalg.norm(eye[0] - eye[3])
    return float(vertical / (2 * horizontal)) if horizontal > 0 else 0.0


def anger_from_blendshapes(shapes: dict[str, float], gain: float) -> float:
    vals = [shapes.get(k, 0.0) for k in ANGER_SHAPES]
    smile = (shapes.get("mouthSmileLeft", 0.0) + shapes.get("mouthSmileRight", 0.0)) / 2
    # sorriso franze as sobrancelhas (medido: brow 0.83 com smile 0.96), então ele suprime
    return float(np.clip(np.mean(vals) * gain, 0.0, 1.0) * (1.0 - smile))


class DrowsyTracker:
    """Calibra o EAR de olho aberto e acusa sonolência após olho fechado contínuo."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.baseline: float | None = None
        self._t0: float | None = None
        self._samples: list[float] = []
        self._closed_since: float | None = None

    @property
    def calibrating(self) -> bool:
        return self.baseline is None

    def update(self, t: float, e: float | None) -> bool:
        if e is None:  # sem rosto não é olho fechado
            self._closed_since = None
            return False
        if self.baseline is None:
            if self._t0 is None:
                self._t0 = t
            self._samples.append(e)
            if t - self._t0 >= self.cfg.calib_secs and len(self._samples) >= 10:
                self.baseline = float(np.median(self._samples))
            return False
        if e < self.baseline * self.cfg.closed_ratio:
            if self._closed_since is None:
                self._closed_since = t
            return t - self._closed_since >= self.cfg.closed_secs
        self._closed_since = None
        return False


def shoulder_width(p: np.ndarray) -> float | None:
    if p[L_SH, 2] < MIN_CONF or p[R_SH, 2] < MIN_CONF:
        return None
    return float(max(np.linalg.norm(p[L_SH, :2] - p[R_SH, :2]), 10.0))


def _body_points(p: np.ndarray) -> np.ndarray | None:
    ids = [i for i in (NOSE, L_SH, R_SH, L_HIP, R_HIP) if p[i, 2] >= MIN_CONF]
    return p[ids, :2] if len(ids) >= 2 else None


def _dist_to_body(pt: np.ndarray, body: np.ndarray) -> float:
    return float(np.min(np.linalg.norm(body - pt, axis=1)))


def arm_factor(p: np.ndarray, wrist: int) -> float:
    """0.6 (braço dobrado) a 1.0 (esticado): soco termina com braço esticado, aceno/abraço não."""
    sh, el = ARM[wrist]
    if min(p[sh, 2], p[el, 2], p[wrist, 2]) < MIN_CONF:
        return NEUTRAL_ARM
    arm_len = np.linalg.norm(p[sh, :2] - p[el, :2]) + np.linalg.norm(p[el, :2] - p[wrist, :2])
    if arm_len <= 0:
        return NEUTRAL_ARM
    extension = float(np.linalg.norm(p[sh, :2] - p[wrist, :2]) / arm_len)  # 1.0 = reto
    return 0.6 + 0.4 * float(np.clip((extension - 0.6) / 0.3, 0.0, 1.0))


def strike_score(
    att_prev: np.ndarray, att: np.ndarray,
    vic_prev: np.ndarray, vic: np.ndarray,
    dt: float, cfg: Config,
) -> float:
    """0..1: pulso do agressor indo rápido e perto do corpo da vítima."""
    if not 0 < dt <= MAX_DT:
        return 0.0
    body_prev, body = _body_points(vic_prev), _body_points(vic)
    scale = shoulder_width(att) or shoulder_width(vic)
    if body_prev is None or body is None or scale is None:
        return 0.0
    best = 0.0
    for w in (L_WR, R_WR):
        if att_prev[w, 2] < MIN_CONF or att[w, 2] < MIN_CONF:
            continue
        d_prev = _dist_to_body(att_prev[w, :2], body_prev)
        d_now = _dist_to_body(att[w, :2], body)
        closing = (d_prev - d_now) / dt / scale
        if d_now / scale > cfg.near_sw:
            continue
        s = (closing - cfg.closing_floor) / (cfg.closing_hi - cfg.closing_floor)
        best = max(best, float(np.clip(s, 0.0, 1.0)) * arm_factor(att, w))
    return best


def point_near_box(pt: np.ndarray, box: np.ndarray, margin: float = 0.3) -> bool:
    """pt dentro da caixa (x1, y1, x2, y2) expandida por margin * lado maior."""
    m = margin * max(box[2] - box[0], box[3] - box[1])
    return bool(box[0] - m <= pt[0] <= box[2] + m and box[1] - m <= pt[1] <= box[3] + m)


def knife_score(
    holder: np.ndarray, victim: np.ndarray | None, knives: list[np.ndarray], cfg: Config
) -> float:
    """Faca na mão vale knife_bonus; faca na mão perto do corpo de outra pessoa vale knife_near_bonus."""
    body = _body_points(victim) if victim is not None else None
    scale = shoulder_width(holder) or (shoulder_width(victim) if victim is not None else None)
    best = 0.0
    for w in (L_WR, R_WR):
        if holder[w, 2] < MIN_CONF or not any(point_near_box(holder[w, :2], k) for k in knives):
            continue
        near = body is not None and scale and _dist_to_body(holder[w, :2], body) / scale <= cfg.near_sw
        best = max(best, cfg.knife_near_bonus if near else cfg.knife_bonus)
    return best


def fuse(strike: float, knife: float, anger: float, cfg: Config) -> float:
    return float(min(1.0, strike + knife + cfg.anger_bonus * anger))


class ThreatTracker:
    """Massa de score numa janela de tempo. ALARME quando a soma passa de alarm_mass:
    1 frame de ruído (<= 1.0) nunca dispara; um soco de 2-3 frames, em qualquer FPS, dispara."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._hist: deque[tuple[float, float]] = deque()

    def update(self, t: float, raw: float) -> tuple[float, str]:
        c = self.cfg
        self._hist.append((t, raw))
        while t - self._hist[0][0] > c.window_s:
            self._hist.popleft()
        peak = max(s for _, s in self._hist)
        if sum(s for _, s in self._hist) >= c.alarm_mass:
            return peak, ALARME
        return peak, ATENCAO if peak >= c.attention else OK
