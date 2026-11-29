import numpy as np

from secam.config import Config
from secam.rules import (
    ALARME, ATENCAO, L_EL, L_HIP, L_SH, L_WR, NOSE, OK, R_HIP, R_SH, R_WR,
    DrowsyTracker, ThreatTracker, anger_from_blendshapes, ear, fuse,
    arm_factor, knife_score, point_near_box, strike_score,
)

CFG = Config()


def person(cx: float, wrist_xy=(0.0, 0.0), bend: float = 0.0) -> np.ndarray:
    """Pessoa sintética: ombros 100 px de largura, centrada em cx, y=300."""
    p = np.zeros((17, 3))
    p[NOSE] = (cx, 200, 1)
    p[L_SH] = (cx - 50, 300, 1)
    p[R_SH] = (cx + 50, 300, 1)
    p[L_HIP] = (cx - 40, 500, 1)
    p[R_HIP] = (cx + 40, 500, 1)
    p[L_WR] = (*wrist_xy, 1)
    sh = p[L_SH, :2]  # cotovelo no meio do ombro->pulso, deslocado em y por `bend` (0 = braço reto)
    p[L_EL] = (*((sh + np.array(wrist_xy)) / 2 + np.array([0.0, bend])), 1)
    p[R_WR] = (cx + 200, 700, 1)  # longe, parado
    return p


def test_ear_open_vs_closed():
    open_eye = np.array([[0, 0], [1, -1.5], [3, -1.5], [4, 0], [3, 1.5], [1, 1.5]], float)
    closed = open_eye * np.array([1, 0.1])
    assert ear(open_eye) > 0.7
    assert ear(closed) < 0.1


def test_drowsy_needs_calibration_then_sustained_closure():
    d = DrowsyTracker(CFG)
    t = 0.0
    while t <= CFG.calib_secs + 0.1:  # olho aberto durante a calibração
        assert d.update(t, 0.30) is False
        t += 0.1
    assert d.baseline is not None and abs(d.baseline - 0.30) < 1e-9
    assert d.update(t, 0.10) is False  # fechou agora
    assert d.update(t + 1.0, 0.10) is False
    assert d.update(t + 2.1, 0.10) is True
    assert d.update(t + 2.2, 0.30) is False  # abriu


def test_blink_is_not_drowsy():
    d = DrowsyTracker(CFG)
    for i in range(60):
        d.update(i * 0.1, 0.30)
    assert d.update(7.0, 0.10) is False
    assert d.update(7.2, 0.30) is False
    assert d.update(7.4, 0.10) is False  # timer reiniciou


def test_no_face_resets_closure():
    d = DrowsyTracker(CFG)
    for i in range(60):
        d.update(i * 0.1, 0.30)
    d.update(7.0, 0.10)
    d.update(7.5, None)
    assert d.update(9.2, 0.10) is False


def test_punch_toward_victim_scores_high():
    att0, att1 = person(0, (60, 300)), person(0, (130, 300))
    vic = person(220)  # corpo da vítima a ~100 px do pulso final
    dt = 0.05  # 70 px em 50 ms ~ 14 larguras de ombro por segundo
    assert strike_score(att0, att1, vic, vic, dt, CFG) == 1.0  # 14 sw/s


def test_arm_factor_straight_bent_and_missing():
    straight, bent = person(0, (130, 300)), person(0, (130, 300), bend=120)
    assert arm_factor(straight, L_WR) == 1.0
    assert arm_factor(bent, L_WR) < 0.7
    hidden = person(0, (130, 300))
    hidden[L_EL, 2] = 0.0
    assert arm_factor(hidden, L_WR) == 0.8  # neutro: cotovelo perdido não zera o score


def test_bent_arm_scores_below_straight_arm_punch():
    vic = person(220)
    s_straight = strike_score(person(0, (60, 300)), person(0, (130, 300)), vic, vic, 0.05, CFG)
    s_bent = strike_score(person(0, (60, 300), 120), person(0, (130, 300), 120), vic, vic, 0.05, CFG)
    assert s_straight == 1.0 and 0.0 < s_bent < 0.7


def test_static_hand_near_victim_scores_zero():
    att = person(0, (130, 300))
    vic = person(220)
    assert strike_score(att, att, vic, vic, 0.05, CFG) == 0.0


def test_fast_motion_away_scores_zero():
    att0, att1 = person(0, (130, 300)), person(0, (60, 300))
    vic = person(220)
    assert strike_score(att0, att1, vic, vic, 0.05, CFG) == 0.0


def test_stale_previous_frame_scores_zero():
    att0, att1 = person(0, (60, 300)), person(0, (130, 300))
    vic = person(220)
    assert strike_score(att0, att1, vic, vic, 2.0, CFG) == 0.0


def test_knife_scores_and_fuse():
    p = person(0, (100, 300))
    box = np.array([95.0, 280.0, 130.0, 330.0])
    far = np.array([800.0, 800.0, 830.0, 850.0])
    assert knife_score(p, None, [box], CFG) == CFG.knife_bonus  # sozinho: só atenção
    assert knife_score(p, person(220), [box], CFG) == CFG.knife_near_bonus  # perto dela: alarme
    assert knife_score(p, person(220), [far], CFG) == 0.0
    assert 2 * CFG.knife_near_bonus >= CFG.alarm_mass > 2 * CFG.knife_bonus
    assert point_near_box(np.array([100.0, 100.0]), np.array([0.0, 0.0, 90.0, 90.0]))
    assert fuse(0.0, CFG.knife_bonus, 0.0, CFG) == CFG.knife_bonus
    assert fuse(1.0, 0.75, 1.0, CFG) == 1.0


def test_anger_from_blendshapes_clipped():
    assert anger_from_blendshapes({}, 2.0) == 0.0
    assert anger_from_blendshapes({k: 1.0 for k in ("browDownLeft", "browDownRight",
        "noseSneerLeft", "noseSneerRight", "mouthFrownLeft", "mouthFrownRight")}, 2.0) == 1.0


def test_smile_suppresses_anger():
    brows = {"browDownLeft": 0.84, "browDownRight": 0.82}
    assert anger_from_blendshapes(brows, 2.0) > 0.2
    smiling = {**brows, "mouthSmileLeft": 0.96, "mouthSmileRight": 0.96}
    assert anger_from_blendshapes(smiling, 2.0) < 0.05


def test_short_punch_reaches_alarme_at_15fps():
    t, dt = ThreatTracker(CFG), 1 / 15
    raw = [0, 0, 0, 0.8, 0.8, 0.8, 0, 0, 0, 0]  # soco realista: 3 frames de ~0.8
    levels = [t.update(i * dt, r)[1] for i, r in enumerate(raw)]
    assert ALARME in levels


def test_single_noisy_frame_does_not_alarm_and_decays():
    t, dt = ThreatTracker(CFG), 1 / 15
    raw = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    levels = [t.update(i * dt, r)[1] for i, r in enumerate(raw)]
    assert ALARME not in levels and levels[-1] == OK


def test_weak_signal_is_attention_only():
    t = ThreatTracker(CFG)
    assert t.update(0.0, 0.5)[1] == ATENCAO
