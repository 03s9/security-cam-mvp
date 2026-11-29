"""python -m secam.record <cena> [--secs 12]  -> rehearsal/<cena>_NN.mp4 (webcam, com contagem)

Cenas e o que esperar (prefixo do nome decide o rótulo em secam.evaluate):
  soco              -> golpe encenado (parando antes de encostar) em direção à sua mãe; deve chegar a ALARME
  faca              -> objeto de plástico/borracha na mão, perto do tronco dela; deve chegar a ALARME
  abraco, parado    -> NÃO deve chegar a ALARME
  olho_fechado      -> 5 s de olho aberto (calibração), depois feche os olhos 3 s+; deve acusar sonolência
  olho_aberto       -> olho aberto o tempo todo; NÃO deve acusar
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--secs", type=float, default=12.0)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default="rehearsal")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    n = len(list(out_dir.glob(f"{args.scene}_*.mp4"))) + 1
    path = out_dir / f"{args.scene}_{n:02d}.mp4"

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("não abriu a câmera (permissão do macOS p/ o terminal?)")
    t_start = time.monotonic()
    writer, frames = None, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        el = time.monotonic() - t_start
        shown = frame.copy()
        if el < 3:
            cv2.putText(shown, f"{args.scene}: comeca em {3 - int(el)}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 3)
        else:
            frames.append((el, frame))
            cv2.putText(shown, f"REC {el - 3:4.1f}/{args.secs:.0f}s", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.imshow("rehearsal", shown)
        if (cv2.waitKey(1) & 0xFF == ord("q")) or el - 3 >= args.secs:
            break
    cap.release()
    cv2.destroyAllWindows()
    if len(frames) < 2:
        raise SystemExit("nada gravado")
    fps = (len(frames) - 1) / (frames[-1][0] - frames[0][0])
    h, w = frames[0][1].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _, f in frames:
        writer.write(f)
    writer.release()
    print(f"gravado: {path} ({len(frames)} frames, {fps:.1f} FPS)")


if __name__ == "__main__":
    main()
