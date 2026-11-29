"""Une YOLO-Pose, YOLO (faca) e MediaPipe Face; devolve um Result por frame."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import BaseOptions, vision
from ultralytics import YOLO

from . import rules
from .config import Config

MODELS = Path(__file__).resolve().parent.parent / "models"
KNIFE_CLASS = 43  # COCO


@dataclass
class Result:
    score: float = 0.0
    level: str = rules.OK
    drowsy: bool = False
    calibrating: bool = True
    ear: float | None = None
    anger: float = 0.0
    people: list[np.ndarray] = field(default_factory=list)
    knives: list[np.ndarray] = field(default_factory=list)


class Detector:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.pose = YOLO(str(MODELS / "yolo11n-pose.pt"))
        self.obj = YOLO(str(MODELS / "yolo11n.pt"))
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODELS / "face_landmarker.task")),
                output_face_blendshapes=True,
                num_faces=2,
            )
        )
        self._drowsy: dict[int, rules.DrowsyTracker] = {}  # um por pessoa (id do track de pose)
        self.threat = rules.ThreatTracker(cfg)
        self._prev: dict[int, np.ndarray] = {}
        self._prev_t: float | None = None

    def _people(self, frame: np.ndarray) -> dict[int, np.ndarray]:
        r = self.pose.track(
            frame, persist=True, conf=self.cfg.pose_conf, device=self.device, verbose=False
        )[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return {}
        kpts = r.keypoints.data.cpu().numpy()
        ids = r.boxes.id.int().cpu().tolist() if r.boxes.id is not None else range(len(kpts))
        return dict(zip(ids, kpts))

    def _knives(self, frame: np.ndarray) -> list[np.ndarray]:
        r = self.obj.predict(
            frame, classes=[KNIFE_CLASS], conf=self.cfg.knife_conf,
            device=self.device, verbose=False,
        )[0]
        return [b for b in r.boxes.xyxy.cpu().numpy()]

    def _faces(self, frame: np.ndarray) -> list[tuple[np.ndarray, float, float]]:
        """Por rosto: (nariz em px, EAR médio, raiva)."""
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = self.face.detect(Image(image_format=ImageFormat.SRGB, data=rgb))
        out = []
        for lm, blend in zip(res.face_landmarks, res.face_blendshapes):
            px = np.array([(p.x * w, p.y * h) for p in lm])  # pixels: EAR depende da proporção
            e = (rules.ear(px[list(rules.LEFT_EYE)]) + rules.ear(px[list(rules.RIGHT_EYE)])) / 2
            shapes = {c.category_name: c.score for c in blend}
            out.append((px[1], e, rules.anger_from_blendshapes(shapes, self.cfg.anger_gain)))
        return out

    @staticmethod
    def _match(nose: np.ndarray, people: dict[int, np.ndarray]) -> int:
        """Id da pessoa cujo nariz (pose) está mais perto do rosto; -1 se nenhuma."""
        cands = [(float(np.linalg.norm(p[rules.NOSE, :2] - nose)), i)
                 for i, p in people.items() if p[rules.NOSE, 2] >= rules.MIN_CONF]
        return min(cands)[1] if cands else -1

    def process(self, frame: np.ndarray, t: float) -> Result:
        people = self._people(frame)
        knives = self._knives(frame)
        faces = self._faces(frame)

        ears: dict[int, float] = {}
        anger = 0.0
        for nose, e, a in faces:
            ears[self._match(nose, people)] = e
            anger = max(anger, a)  # não sabemos quem é "você"; o bônus é pequeno
        drowsy = False
        for pid in set(ears) | set(self._drowsy):  # quem sumiu recebe None e zera o timer
            tracker = self._drowsy.setdefault(pid, rules.DrowsyTracker(self.cfg))
            drowsy |= tracker.update(t, ears.get(pid))

        strike, knife = 0.0, 0.0
        dt = t - self._prev_t if self._prev_t is not None else 0.0
        for a_id, a in people.items():
            knife = max(knife, rules.knife_score(a, None, knives, self.cfg))
            for v_id, v in people.items():
                if a_id == v_id:
                    continue
                knife = max(knife, rules.knife_score(a, v, knives, self.cfg))
                if a_id in self._prev and v_id in self._prev:
                    strike = max(
                        strike,
                        rules.strike_score(self._prev[a_id], a, self._prev[v_id], v, dt, self.cfg),
                    )
        score, level = self.threat.update(t, rules.fuse(strike, knife, anger, self.cfg))

        self._prev, self._prev_t = people, t
        return Result(
            score=score, level=level, drowsy=drowsy,
            calibrating=not self._drowsy or any(d.calibrating for d in self._drowsy.values()),
            ear=next(iter(ears.values()), None), anger=anger,
            people=list(people.values()), knives=knives,
        )
