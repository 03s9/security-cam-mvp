"""python -m secam [--live] [--source video.mp4] [--no-window] [--config config.yaml]"""
from __future__ import annotations

import argparse
import time

import cv2

from . import rules
from .actions import ClipRecorder, Cooldown, play_sound, purge_old
from .config import Config
from .detector import Detector, Result
from .ui import draw_skeleton

COLORS = {rules.OK: (0, 200, 0), rules.ATENCAO: (0, 200, 255), rules.ALARME: (0, 0, 255)}


def draw(frame, r: Result, live: bool, paused: bool, skeleton_only: bool = False) -> None:
    draw_skeleton(frame, r.people, show_conf=skeleton_only)
    for k in r.knives:
        cv2.rectangle(frame, tuple(map(int, k[:2])), tuple(map(int, k[2:])), (0, 0, 255), 2)
    if skeleton_only:
        cv2.putText(frame, f"SKELETON-ONLY  pessoas: {len(r.people)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
        return
    color = (0, 0, 255) if r.drowsy else COLORS[r.level]
    ear = "--" if r.ear is None else f"{r.ear:.2f}"
    lines = [
        f"{'LIVE' if live else 'DRY-RUN'}{' [PAUSADO]' if paused else ''}",
        f"ameaca {r.score:.2f} {r.level}  raiva {r.anger:.2f}",
        f"EAR {ear}{'  (calibrando: olhos abertos)' if r.calibrating else ''}",
    ]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if r.level == rules.ALARME or r.drowsy:
        msg = "SONOLENCIA" if r.drowsy and r.level != rules.ALARME else "AMEACA"
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 0, 255), 8)
        cv2.putText(frame, f"ALERTA: {msg}", (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--source", help="arquivo de vídeo em vez da webcam")
    ap.add_argument("--live", action="store_true", help="liga a sirene (padrão: dry-run)")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--skeleton-only", action="store_true",
                    help="só mostra o esqueleto e a confiança do braço; sem alarme nem clipe")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    purged = purge_old(cfg.clips_dir, cfg.retention_days)
    if purged:
        print(f"retenção: {purged} clipe(s) antigo(s) apagado(s)")

    cap = cv2.VideoCapture(args.source if args.source else cfg.camera)
    if not cap.isOpened():
        raise SystemExit("não abriu a câmera/vídeo (permissão de câmera do macOS p/ o terminal?)")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    det, clips, cool = Detector(cfg), ClipRecorder(cfg), Cooldown(cfg.cooldown_s)
    paused, n, t0, mode = False, 0, time.monotonic(), "LIVE" if args.live else "DRY-RUN"
    print(f"{mode}: 'p' pausa, 'q' sai")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = n / video_fps if args.source else time.monotonic() - t0
            n += 1
            r = Result() if paused else det.process(frame, t)

            kind = "ameaca" if r.level == rules.ALARME else "sonolencia" if r.drowsy else None
            if kind and not args.skeleton_only and cool.ready(kind, t):
                print(f"[{t:7.1f}s] EVENTO {kind} score={r.score:.2f} ear={r.ear}")
                clips.trigger(kind, t)
                if args.live:
                    play_sound(cfg.sound)

            draw(frame, r, args.live, paused, args.skeleton_only)
            saved = clips.push(t, frame)
            if saved:
                print(f"clipe salvo: {saved}")
            if not args.no_window:
                cv2.imshow("secam", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("p"):
                    paused = not paused
            if args.max_frames and n >= args.max_frames:
                break
    finally:
        saved = clips.flush()
        if saved:
            print(f"clipe salvo: {saved}")
        cap.release()
        cv2.destroyAllWindows()
        print(f"{n} frames em {time.monotonic() - t0:.1f}s ({n / (time.monotonic() - t0):.1f} FPS)")


if __name__ == "__main__":
    main()
