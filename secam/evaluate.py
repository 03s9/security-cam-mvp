"""python -m secam.evaluate rehearsal/ [--config config.yaml]  -> matriz de acertos por vídeo."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from . import rules
from .config import Config
from .detector import Detector

# prefixo do arquivo -> (esperado ameaça, esperado sonolência)
EXPECT = {
    "soco": (True, False),
    "faca": (True, False),
    "abraco": (False, False),
    "parado": (False, False),
    "olho_fechado": (False, True),
    "olho_aberto": (False, False),
}


def expected(name: str) -> tuple[bool, bool] | None:
    # prefixo mais longo primeiro: "olho_fechado_01" não pode casar com outro
    for prefix in sorted(EXPECT, key=len, reverse=True):
        if name.startswith(prefix):
            return EXPECT[prefix]
    return None


def run(path: Path, cfg: Config) -> tuple[bool, bool, float]:
    det = Detector(cfg)  # novo por vídeo: tracker, EMA e calibração zerados
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n, threat, drowsy, peak = 0, False, False, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = det.process(frame, n / fps)
        n += 1
        threat |= r.level == rules.ALARME
        drowsy |= r.drowsy
        peak = max(peak, r.score)
    cap.release()
    return threat, drowsy, peak


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = Config.load(args.config)

    files = sorted(Path(args.folder).glob("*.mp4"))
    if not files:
        raise SystemExit(f"nenhum .mp4 em {args.folder} (grave com: python -m secam.record soco)")
    fails = 0
    print(f"{'arquivo':28} {'esp.ameaça':>10} {'obt.':>5} {'esp.sono':>9} {'obt.':>5} {'pico':>5}  ok?")
    for f in files:
        exp = expected(f.stem)
        if exp is None:
            print(f"{f.name:28} prefixo desconhecido, ignorado")
            continue
        threat, drowsy, peak = run(f, cfg)
        good = (threat, drowsy) == exp
        fails += not good
        print(f"{f.name:28} {exp[0]!s:>10} {threat!s:>5} {exp[1]!s:>9} {drowsy!s:>5} {peak:5.2f}  {'OK' if good else 'FALHOU'}")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
