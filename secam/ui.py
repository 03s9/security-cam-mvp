"""Desenho do esqueleto COCO (17 pontos) sobre o frame."""
from __future__ import annotations

import cv2
import numpy as np

from . import rules

BONES = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)
PALETTE = ((255, 200, 0), (0, 200, 255), (200, 0, 255), (0, 255, 120))
ARM_POINTS = (rules.L_EL, rules.R_EL, rules.L_WR, rules.R_WR)


def draw_skeleton(frame: np.ndarray, people: list[np.ndarray], show_conf: bool = False) -> None:
    for i, p in enumerate(people):
        color = PALETTE[i % len(PALETTE)]
        ok = p[:, 2] >= rules.MIN_CONF
        for a, b in BONES:
            if ok[a] and ok[b]:
                cv2.line(frame, tuple(map(int, p[a, :2])), tuple(map(int, p[b, :2])), color, 2)
        for k in range(17):
            if ok[k]:
                cv2.circle(frame, tuple(map(int, p[k, :2])), 4, color, -1)
        if show_conf:  # confiança dos pontos do braço: some quando o modelo perde cotovelo/pulso
            for k in ARM_POINTS:
                x, y = map(int, p[k, :2])
                cv2.putText(frame, f"{p[k, 2]:.2f}", (x + 6, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color if ok[k] else (0, 0, 255), 1)
