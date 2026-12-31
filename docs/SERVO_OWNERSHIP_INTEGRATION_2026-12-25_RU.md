# Интеграция ownership gate в полный Python-сервер

Дата: 25.12.2026

## Область изменений

Полный исходник сервера из `AI-Robot-Server-dev.zip` сохранён в `AI-Robot-Server-dev/`. В эту копию добавлен централизованный gate для шести суставов ног:

`7, 8, 9, 11, 12, 13`.

Основная точка контроля — `modules/servo_controller.py`:
- `set_servo()` — проверяет одиночную запись;
- `set_all_servos()` — рассматривает полный кадр как затрагивающий защищённые каналы и отклоняет его целиком;
- анимации и motion primitives получают lease и продлевают его heartbeat на каждом кадре;
- `SAFETY` вытесняет обычного владельца и удерживает защитную блокировку 3 секунды;
- без активного lease прежние legacy writers остаются совместимыми;
- запись остальных 16 каналов отдельными командами разрешена при lease ног.

`modules/servo_command_dispatch.py` — общий путь ручных WebSocket-команд `servo` / `servo_multi`. `RobotBrain.handle_command()` использует его и возвращает `rejected`, если запись запрещена.

## Найденные обходные пути, закрытые в этом изменении

1. Emotion/voice/manual/idle full-frame writes проходят через `ServoController.set_all_servos()`.
2. Vision tracking больше не перезаписывает массив `current_angles/target_angles` напрямую: он пишет только два head-tracking канала через `set_servo()`.
3. WebSocket vision `servo_update` фильтрует шесть leg channels при активном владельце; последние отправленные значения защищённых каналов сохраняются для последующей delta-синхронизации.
4. Ручная команда `servo` рассылается как частичная команда одного канала. `servo_multi` рассылает полный кадр только при принятой записи.
5. Wing flap переведён с full-frame на частичные записи только каналов 0 и 3.
6. Idle watchdog не рассылает кадр, если его запись была отклонена.
7. `_notify_servo_frame()` проверяет поколение ownership перед отложенной WebSocket-отправкой, чтобы старый queued frame не ушёл после смены владельца.

## Семантика владельцев

- `PPO` — будущий владелец ног; должен вызывать `claim("PPO")`, регулярно `heartbeat("PPO")`, писать с `owner="PPO"` и вызвать `release("PPO")` при штатном завершении.
- `MANUAL` — ручные servo-команды.
- `ANIMATION` — анимации.
- `BEHAVIOR` — motion primitives.
- `VISION` — отдельные head-tracking каналы.
- `VOICE_EMOTION`, `IDLE_WATCHDOG`, `WING_FLAP` — соответствующие подсистемы.
- `SAFETY` — немедленное вытеснение с 3-секундным safety hold.

Полные 22-канальные кадры блокируются целиком, если активный владелец ног — другой источник. Это намеренно: частичное применение кадра могло бы создать несогласованную позу. Для независимых каналов предусмотрен `set_servo()`.

## Тесты

Файлы:
- `tests/test_servo_ownership_integration.py` — 9 тестов.
- `tests/test_websocket_servo_dispatch.py` — 2 теста.
- `modules/servo_command_dispatch.py` — функция диспетчеризации, используемая `RobotBrain.handle_command()`.

Команда:

```bash
python -m unittest discover -s tests -p "test_*servo*.py" -v
```

Результат на момент сборки: **12/12 passed**. Static ownership audit: **14/14 passed**. Дополнительно Stage 14 offline policies: **13/13**, RL transfer contract: **10/10**.

## Ограничения проверки

- Изменённые Python-файлы прошли `py_compile`.
- Полный `websocket_server.py` не удалось импортировать в текущем sandbox: отсутствует runtime dependency `qdrant_client`. Поэтому реальный FastAPI/WebSocket runtime и сеть не запускались.
- Fake WebSocket тестирует общий dispatcher, который вызывает `RobotBrain.handle_command()`, но не подменяет собой полноценный сетевой integration test.
- Не проверялись аппаратные PCA9685, ESP32, физические servo timings, watchdog на устройстве и аварийное отключение питания.
- Stage 14 IMU patch остаётся отдельной интеграционной веткой и не объявляется полностью слитым с полным runtime-сервером.

## Следующий шаг

1. Восстановить зависимости полного сервера и выполнить тесты через настоящий `handle_text_message()` / FastAPI WebSocket endpoint с fake device.
2. Добавить тесты reconnect, задержки отправки, потерянных пакетов и устаревших кадров.
3. Только после этого переходить к программной эмуляции потери связи и командного watchdog.


## Дополнение 25.12.2026 (вечер)

- Core deps (fastapi, uvicorn, websockets, qdrant-client, …) установлены; тяжёлые ML-пакеты замоканы — `websocket_server` импортируется.
- Добавлен `tests/test_websocket_emulated_esp32.py`: device ping, imu_contacts/device_state, lease expiry, SAFETY hold, IMU stale.
- Ownership suites без регрессий: 12/12.
- Live uvicorn + настоящий сетевой WebSocket-клиент ещё не прогонялись (TestClient имеет ограничения на первый receive/disconnect). Аппаратура не подключалась.

## Дополнение 25.12.2026 (вечер-2)
- Live uvicorn + websockets ESP32 emulator: 13/13 PASS.
- imu_contacts merged; disconnect→emergency_stop(device_disconnected) подтверждён при is_animating.
