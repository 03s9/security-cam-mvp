"""Regressão: alarme sonoro por padrão e alerta vermelho que não some em meio segundo."""
import sys

import cv2
import numpy as np

import secam.__main__ as app
from secam import rules
from secam.actions import AlertLatch
from secam.detector import Result


def test_alert_latch_holds_after_condition_ends():
    latch = AlertLatch(hold_s=3.0)
    assert latch.update(10.0, "ameaca") == "ameaca"
    assert latch.update(11.0, None) == "ameaca"  # soco acabou, alerta continua
    assert latch.update(13.2, None) is None  # só some depois de hold_s
    assert latch.update(14.0, "sonolencia") == "sonolencia"


def test_draw_alert_paints_red_border_and_tint():
    frame = np.full((120, 160, 3), 100, np.uint8)
    app.draw(frame, Result(), live=True, paused=False, alert="AMEACA")
    b, g, r = (int(v) for v in frame[1, 1])
    assert r > 200 and b < 60 and g < 60  # borda vermelha
    assert frame[60, 80, 2] > frame[60, 80, 0]  # miolo com tom avermelhado


def test_no_alert_leaves_frame_unpainted():
    frame = np.full((120, 160, 3), 100, np.uint8)
    app.draw(frame, Result(), live=True, paused=False, alert=None)
    assert tuple(frame[1, 1]) == (100, 100, 100)


class AlarmingDetector:
    def __init__(self, cfg):
        pass

    def process(self, frame, t):
        return Result(score=1.0, level=rules.ALARME, calibrating=False)


def run_main(tmp_path, monkeypatch, *extra):
    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 15, (64, 48))
    for _ in range(15):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"clips_dir: {tmp_path / 'clips'}\n")
    played = []
    monkeypatch.setattr(app, "Detector", AlarmingDetector)
    monkeypatch.setattr(app, "play_sound", played.append)
    monkeypatch.setattr(sys, "argv", ["secam", "--source", str(video), "--no-window",
                                      "--config", str(cfg), *extra])
    app.main()
    return played


def test_sound_plays_by_default(tmp_path, monkeypatch):
    assert len(run_main(tmp_path, monkeypatch)) == 1  # 1 evento (cooldown evita repetir)


def test_dry_run_flag_silences_sound(tmp_path, monkeypatch):
    assert run_main(tmp_path, monkeypatch, "--dry-run") == []
