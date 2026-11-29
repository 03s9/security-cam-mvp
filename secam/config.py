from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    # entrada / saída
    camera: int = 0
    clips_dir: str = "clips"
    pre_s: float = 10.0
    post_s: float = 10.0
    cooldown_s: float = 30.0
    alert_hold_s: float = 3.0  # alerta vermelho fica na tela por este tempo após o evento
    retention_days: int = 7
    sound: str = "/System/Library/Sounds/Sosumi.aiff"
    # sonolência
    calib_secs: float = 5.0
    closed_ratio: float = 0.7  # EAR < baseline * ratio => olho fechado
    closed_secs: float = 2.0
    # ameaça (unidades: larguras de ombro e larguras de ombro por segundo)
    closing_floor: float = 1.5
    closing_hi: float = 6.0
    near_sw: float = 1.5
    knife_bonus: float = 0.35
    knife_near_bonus: float = 0.75  # faca na mão perto de outra pessoa
    anger_bonus: float = 0.15
    anger_gain: float = 2.0
    attention: float = 0.4
    window_s: float = 0.5
    alarm_mass: float = 1.5  # soma dos scores na janela p/ ALARME (1 frame sozinho nunca passa)
    # modelos
    pose_conf: float = 0.4
    knife_conf: float = 0.35

    @classmethod
    def load(cls, path: str | None) -> Config:
        if not path:
            return cls()
        raw = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"chaves desconhecidas em {path}: {sorted(unknown)}")
        return cls(**raw)
