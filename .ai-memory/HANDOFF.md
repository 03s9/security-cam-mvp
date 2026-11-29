# HANDOFF — secam v1 (MVP segurança por webcam)
- **Meta**: webcam do MacBook detecta ameaça (pose 2 pessoas + faca + raiva) e sonolência (EAR por pessoa); som + tela + clipe. 100% local.
- **Código**: secam/{rules,detector,actions,config,__main__,record,evaluate}.py; config.yaml; tests/{test_rules,test_detector}.py; secam/ui.py (esqueleto 17 pts, --skeleton-only); arm_factor (extensão do braço) multiplica strike_score.
- **Testes**: pytest 25 ok (inclui soco sintético 15 FPS -> ALARME, faca perto -> ALARME, 2 rostos com baseline separado). Pipeline real em vídeo-arquivo ok (~30 FPS, evento + clipe).
- **NÃO verificado pelo agente**: câmera ao vivo (usuário rodou e gerou clipes em clips/; resultados dele não revisados), soco/faca/abraço/olho fechado reais, limiares (closing_floor/hi, alarm_mass).
- **Cortado**: detecção de punho fechado, LSTM, notificação externa, VLM (fase 2).
- **Próximo passo**: autorizar câmera no terminal; `python -m secam.record soco|abraco|olho_fechado...`; `python -m secam.evaluate rehearsal/`; ajustar config.yaml.
- **Pendente**: commit/push só com autorização do usuário.
- **Branch fix/alarme-sonoro-e-alerta-visual (NÃO commitada)**: som agora padrão (--dry-run silencia; --live removida); AlertLatch segura alerta vermelho 3 s + tom vermelho no quadro; tests/test_alert.py.
