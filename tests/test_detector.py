"""Detector com modelos trocados por stubs: testa a lógica de fusão, pares e rostos."""
import numpy as np

from secam import rules
from secam.config import Config
from secam.detector import Detector
from test_rules import person  # tests/ está no sys.path pelo pytest (rootdir/conftest-less)

CFG = Config()
FRAME = np.zeros((10, 10, 3), np.uint8)


def make(people_seq, knives=None, faces_seq=None) -> Detector:
    d = Detector.__new__(Detector)
    d.cfg, d._drowsy, d._prev, d._prev_t = CFG, {}, {}, None
    d.threat = rules.ThreatTracker(CFG)
    peo, fac = iter(people_seq), iter(faces_seq or [[]] * len(people_seq))
    d._people = lambda f: next(peo)
    d._knives = lambda f: list(knives or [])
    d._faces = lambda f: next(fac)
    return d


def test_punch_between_two_tracked_people_alarms():
    victim = person(220)
    wrists = [60, 60, 95, 130, 165, 165, 165, 165]  # ~40 cm em 200 ms a 15 FPS (5 sw/s)
    seq = [{1: person(0, (x, 300)), 2: victim} for x in wrists]
    d = make(seq)
    levels = [d.process(FRAME, i / 15).level for i in range(len(seq))]
    assert rules.ALARME in levels


def test_hug_like_static_contact_does_not_alarm():
    seq = [{1: person(0, (150, 300)), 2: person(220)}] * 10
    d = make(seq)
    assert all(d.process(FRAME, i / 15).level != rules.ALARME for i in range(10))


def test_knife_near_other_person_alarms_without_any_motion():
    box = np.array([95.0, 280.0, 130.0, 330.0])
    seq = [{1: person(0, (100, 300)), 2: person(220)}] * 6
    d = make(seq, knives=[box])
    assert rules.ALARME in [d.process(FRAME, i / 15).level for i in range(6)]


def test_drowsiness_is_tracked_per_person():
    """Dois rostos alternando EAR: um fecha os olhos, o outro não. Só o dele acusa."""
    people = {1: person(0), 2: person(400)}
    n = int((CFG.calib_secs + 3) * 15)
    faces = []
    for i in range(n):
        closed = i / 15 > CFG.calib_secs + 0.2
        faces.append([
            (people[1][rules.NOSE, :2], 0.10 if closed else 0.30, 0.0),  # pessoa 1 fecha
            (people[2][rules.NOSE, :2], 0.30, 0.0),                      # pessoa 2 aberta
        ])
    d = make([people] * n, faces_seq=faces)
    res = [d.process(FRAME, i / 15) for i in range(n)]
    assert res[-1].drowsy and not res[0].drowsy
    assert d._drowsy[1].baseline == d._drowsy[2].baseline == 0.30  # baselines não se misturam
