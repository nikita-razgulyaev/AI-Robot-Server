# Аудит владения сервоприводами ног на сервере Stage 14

Дата: 25.12.2026. Только статическое чтение переданного среза; server runtime не запускался.

## Наблюдаемые пути записи

В `modules/servo_controller.py` низкоуровневые `set_servo()` и `set_all_servos()` обновляют command angles. `set_all_servos()` затрагивает все 22 канала, включая leg channels 7,8,9,11,12,13. Кадры анимаций через `play_frames()` также вызывают `set_all_servos()` для всех 22 каналов. `smooth_return_to_default()` и `emergency_stop()` тоже меняют все 22 канала.

В переданном `websocket_server.py` прямые пути к этим операциям доступны через `servo`, `servo_multi`, `animation`, команды поведения/локомоции и voice/emotion path: `set_all_servos(servo_angles)` либо `play_animation(...)`. В `modules/behavior.py` реакции запускают animation через тот же ServoController.

## Что уже защищено и чего недостаточно

- `is_animating` предотвращает одновременный запуск нескольких `play_animation()`/`play_motion()` вызовов в соответствующих методах.
- Это не блокирует прямые вызовы `set_servo()`/`set_all_servos()`, voice/emotion pose, manual servo commands, smooth return или emergency stop.
- В этом переданном срезе нет отдельного `set_leg_servos()` и нет channel-level lock/ownership guard для шести leg channels.
- `behavior.py` импортирует `modules.arbiter`, но реализация `arbiter.py` отсутствует в данном Stage 14 patch; нельзя подтвердить, что arbiter централизует все servo writers.
- Сам Stage 14 server bundle является патчем, а не полной копией сервера; ряд импортируемых модулей отсутствует. Runtime и полный call graph проверить невозможно.

## Вывод

Эксклюзивное владение каналами 7,8,9,11,12,13 будущим RL controller не обеспечено доказанным механизмом в переданном серверном срезе. До подключения PPO нужно добавить единый ownership gate на уровне ServoController/command dispatcher: owner lease для шести leg channels, отклонение конфликтующих команд, явный приоритет SAFETY, безопасная отмена текущего владельца и тесты конкурирующих writers. Нельзя решать это только флагом `is_animating`.

## Что не менялось

В этом аудите не добавлялся lock и не менялась маршрутизация: это архитектурное изменение повлияет на существующее поведение робота и должно быть отдельно реализовано и протестировано после изучения полной версии сервера.


## Дополнение 25.12.2026 — последующая интеграция в полный сервер

Этот документ описывает первоначальный аудит/офлайн-политику Stage 14 patch. После получения полного исходника интеграция ownership gate выполнена отдельно в `AI-Robot-Server-dev/`. См. `AI-Robot-Server-dev/docs/SERVO_OWNERSHIP_INTEGRATION_2026-12-25_RU.md`.

Не путать:
- Stage 14 patch: тестируемые offline policies и IMU telemetry additions, не являющиеся полной копией runtime.
- `AI-Robot-Server-dev/`: полный runtime, где ownership gate встроен в ServoController и основные writer paths.

Полный WebSocket runtime и физическое устройство пока не проверены.
