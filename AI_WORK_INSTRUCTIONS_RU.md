# Инструкции ИИ — полный Python-сервер робота

## Контекст

Этот каталог — полный Python runtime из `AI-Robot-Server-dev.zip`. Он отвечает за FastAPI/WebSocket, RobotBrain, поведение, анимации, ручные команды и маршрутизацию сервоприводов.

Для переноса PPO на робота также читать:
- корневой `AI_WORK_INSTRUCTIONS_RU.md` пакета;
- `PROJECT_STATUS_RU.md`;
- `owl-reinforcement-learning/docs/OBSERVATION_ACTION_CONTRACT_RU.md`;
- `owl-reinforcement-learning/docs/OBSERVATION_FEATURE_AVAILABILITY_FULL_2026-12-25_RU.md`;
- `docs/SERVO_OWNERSHIP_INTEGRATION_2026-12-25_RU.md`.

## Ownership gate

Единая реализация: `modules/leg_servo_ownership.py`. Интеграция: `modules/servo_controller.py`.

Защищённые servo IDs: 7, 8, 9, 11, 12, 13.

Любая новая запись сервопривода должна идти через `ServoController.set_servo()` или `set_all_servos()`. Запрещено напрямую менять `current_angles` / `target_angles` как способ отправки команды или писать в PCA9685 в обход контроллера.

Полные 22-канальные кадры при активном чужом владельце отклоняются целиком. Если подсистема должна управлять только отдельными незанятыми каналами, она обязана отправлять частичную команду через `set_servo()` и частичный WebSocket payload, не формируя полный устаревший кадр.

Для PPO:
1. `servos.leg_ownership.claim("PPO")`;
2. heartbeat не реже lease timeout;
3. `set_servo(..., owner="PPO")` / `set_all_servos(..., owner="PPO")`;
4. release при штатной остановке;
5. SAFETY всегда имеет право вытеснить PPO.

Не отключать safety hold и не сокращать таймаут без отдельного анализа гонок.

## Проверки

```bash
python -m unittest discover -s tests -p "test_*servo*.py" -v
python scripts/test_behavior.py
python -m py_compile modules/servo_controller.py modules/leg_servo_ownership.py modules/servo_command_dispatch.py modules/robot_brain.py modules/wing_flap.py websocket_server.py
```

Для импорта и запуска полного runtime нужны зависимости из `requirements.txt` / project setup; отсутствие зависимости не является успешным runtime-тестом.

## Ограничения

`device_state` содержит командные/интерполированные углы ESP32, а не независимые encoder measurements. Не использовать эти значения как измерение суставов в PPO observation.

Не добавлять PPO inference adapter, пока не закрыты источники всех 52 features, provenance checkpoint и согласование частоты/семантики IMU.

## Правило передачи

Перед окончанием каждой рабочей сессии обновить статус/инструкции и предоставить единый ZIP всего проекта, включая PPO, полный Python-сервер, Stage 14 IMU reference patch и ESP32 firmware.
