# secam: MVP local de segurança por webcam

Detecta no MacBook, sem enviar nada para fora: **ameaça física** (pulso rápido em direção a outra pessoa, faca na mão, raiva como bônus) e **sonolência** (olho fechado ≥ 2 s). Gera alerta na tela, som e clipe `.mp4`.
Não é dispositivo de segurança real. Não use como única proteção.

## Setup
```bash
uv sync        # cria .venv com Python 3.12 e instala as dependências
mkdir -p models && curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
.venv/bin/python -c "from ultralytics import YOLO; YOLO('models/yolo11n-pose.pt'); YOLO('models/yolo11n.pt')"
```
macOS: Ajustes > Privacidade > Câmera, autorize o terminal que vai rodar.

## Uso
```bash
.venv/bin/python -m secam                    # DRY-RUN (padrão): mostra score e grava clipe, sem sirene
.venv/bin/python -m secam --live             # liga a sirene
.venv/bin/python -m secam --source video.mp4 --no-window
```
Teclas: `p` pausa a detecção (palavra de segurança do ensaio), `q` sai. Os primeiros 5 s calibram o seu EAR: olhos abertos olhando para a câmera.
Clipes em `clips/` (10 s antes + 10 s depois), apagados após 7 dias. Nunca saem da máquina.

## Esqueleto
O YOLO-Pose devolve 17 pontos por pessoa, desenhados ao vivo e nos clipes. As regras usam nariz, ombros, cotovelos, pulsos e quadris. Um soco só pontua cheio com o braço esticado (fator 0,6 a 1,0 pela extensão ombro-pulso); se cotovelo ou ombro não aparecem, o fator é neutro (0,8).
```bash
.venv/bin/python -m secam --skeleton-only   # só esqueleto + confiança de cotovelo/pulso, sem alarme nem clipe
```
Soco de frente para a câmera encurta o braço na imagem e reduz o fator. Prefira enquadrar de lado ou em diagonal.

## Ensaio e calibração
Posicione vocês dois a ~1 a 1,5 m, tronco e braços visíveis.
```bash
.venv/bin/python -m secam.record soco        # também: faca, abraco, parado, olho_aberto, olho_fechado
.venv/bin/python -m secam.evaluate rehearsal/
```
`olho_fechado`: 5 s de olho aberto, depois feche por 3 s ou mais. Se `abraco` disparar, suba `closing_floor`/`near_sw` ou `alarm_mass` em `config.yaml`.

## Limites conhecidos
Abraço com corpos sobrepostos confunde a pose. Sem rosto visível (cabeça baixa) a sonolência não é medida. Punho fechado não é detectado. A faca é só um bônus de score (YOLO nano).

## Teste
```bash
.venv/bin/python -m pytest -q
```
