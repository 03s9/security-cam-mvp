# REPO_MAP.md — Mapa Neural de Símbolos e Conexões

> Atualizado em: `2026-11-29 19:33:06` | Hash do código: `0b2eb2873536` (se `build_neural_map.py . --check` sair com 1, regenere este mapa)
> **Instrução para IAs (Antigravity, Cursor, Claude Code)**: Use os intervalos `[L<inicio>-L<fim>]` abaixo para ler apenas as linhas necessárias (`StartLine`/`EndLine`). Nunca leia arquivos inteiros grandes sem consultar este mapa.

**Resumo do Grafo**: `12` arquivos indexados | `79` símbolos mapeados.

### `secam/__init__.py` (Python, 0 lines)
  - *(no top-level symbols extracted)*

### `secam/__main__.py` (Python, 114 lines)
  - `def draw()` [L19-L45]
  - `def main()` [L48-L110]

### `secam/actions.py` (Python, 106 lines)
  - `class ClipRecorder` [L16-L68]
    - `def ClipRecorder.__init__()` [L19-L24]
    - `def ClipRecorder.push()` [L26-L40]
    - `def ClipRecorder.trigger()` [L42-L46]
    - `def ClipRecorder.flush()` [L48-L54]
    - `def ClipRecorder._write()` [L56-L68]
  - `class Cooldown` [L71-L80]
    - `def Cooldown.__init__()` [L72-L74]
    - `def Cooldown.ready()` [L76-L80]
  - `class AlertLatch` [L83-L94]
    - `def AlertLatch.__init__()` [L86-L89]
    - `def AlertLatch.update()` [L91-L94]
  - `def play_sound()` [L97-L98]
  - `def purge_old()` [L101-L106]

### `secam/config.py` (Python, 47 lines)
  - `class Config` [L10-L47]
    - `def Config.load()` [L40-L47]

### `secam/detector.py` (Python, 124 lines)
  - `class Result` [L22-L30]
  - `class Detector` [L33-L124]
    - `def Detector.__init__()` [L34-L49]
    - `def Detector._people()` [L51-L59]
    - `def Detector._knives()` [L61-L66]
    - `def Detector._faces()` [L68-L79]
    - `def Detector._match()` [L82-L86]
    - `def Detector.process()` [L88-L124]

### `secam/evaluate.py` (Python, 75 lines)
  - `def expected()` [L24-L29]
  - `def run()` [L32-L47]
  - `def main()` [L50-L71]

### `secam/record.py` (Python, 67 lines)
  - `def main()` [L19-L63]

### `secam/rules.py` (Python, 169 lines)
  - `def ear()` [L28-L32]
  - `def anger_from_blendshapes()` [L35-L39]
  - `class DrowsyTracker` [L42-L72]
    - `def DrowsyTracker.__init__()` [L45-L50]
    - `def DrowsyTracker.calibrating()` [L53-L54]
    - `def DrowsyTracker.update()` [L56-L72]
  - `def shoulder_width()` [L75-L78]
  - `def _body_points()` [L81-L83]
  - `def _dist_to_body()` [L86-L87]
  - `def arm_factor()` [L90-L99]
  - `def strike_score()` [L102-L125]
  - `def point_near_box()` [L128-L131]
  - `def knife_score()` [L134-L146]
  - `def fuse()` [L149-L150]
  - `class ThreatTracker` [L153-L169]
    - `def ThreatTracker.__init__()` [L157-L159]
    - `def ThreatTracker.update()` [L161-L169]

### `secam/ui.py` (Python, 31 lines)
  - `def draw_skeleton()` [L17-L31]

### `tests/test_alert.py` (Python, 65 lines)
  - `def test_alert_latch_holds_after_condition_ends()` [L13-L18]
  - `def test_draw_alert_paints_red_border_and_tint()` [L21-L26]
  - `def test_no_alert_leaves_frame_unpainted()` [L29-L32]
  - `class AlarmingDetector` [L35-L40]
    - `def AlarmingDetector.__init__()` [L36-L37]
    - `def AlarmingDetector.process()` [L39-L40]
  - `def run_main()` [L43-L57]
  - `def test_sound_plays_by_default()` [L60-L61]
  - `def test_dry_run_flag_silences_sound()` [L64-L65]

### `tests/test_detector.py` (Python, 60 lines)
  - `def make()` [L13-L21]
  - `def test_punch_between_two_tracked_people_alarms()` [L24-L30]
  - `def test_hug_like_static_contact_does_not_alarm()` [L33-L36]
  - `def test_knife_near_other_person_alarms_without_any_motion()` [L39-L43]
  - `def test_drowsiness_is_tracked_per_person()` [L46-L60]

### `tests/test_rules.py` (Python, 149 lines)
  - `def person()` [L13-L25]
  - `def test_ear_open_vs_closed()` [L28-L32]
  - `def test_drowsy_needs_calibration_then_sustained_closure()` [L35-L45]
  - `def test_blink_is_not_drowsy()` [L48-L54]
  - `def test_no_face_resets_closure()` [L57-L63]
  - `def test_punch_toward_victim_scores_high()` [L66-L70]
  - `def test_arm_factor_straight_bent_and_missing()` [L73-L79]
  - `def test_bent_arm_scores_below_straight_arm_punch()` [L82-L86]
  - `def test_static_hand_near_victim_scores_zero()` [L89-L92]
  - `def test_fast_motion_away_scores_zero()` [L95-L98]
  - `def test_stale_previous_frame_scores_zero()` [L101-L104]
  - `def test_knife_scores_and_fuse()` [L107-L117]
  - `def test_anger_from_blendshapes_clipped()` [L120-L123]
  - `def test_smile_suppresses_anger()` [L126-L130]
  - `def test_short_punch_reaches_alarme_at_15fps()` [L133-L137]
  - `def test_single_noisy_frame_does_not_alarm_and_decays()` [L140-L144]
  - `def test_weak_signal_is_attention_only()` [L147-L149]
