# Offline control policies — 25.12.2026

Эти модули добавлены как проверяемые политики; они **не подключены к текущему runtime ServoController**. Переданный серверный каталог является неполным patch. Неизвестные writer paths нельзя безопасно подключить или объявить закрытыми без полной копии сервера.

## 1. Эксклюзивное владение шестью суставами

Файл: `modules/leg_servo_ownership.py`

Защищаемые каналы: `7, 8, 9, 11, 12, 13`.

Модель:
- обычный владелец получает lease через `claim(owner)`;
- владелец продлевает lease через `heartbeat(owner)`;
- освобождает через `release(owner)`;
- lease автоматически истекает по монотонным часам;
- другой writer не может менять ни один из шести каналов;
- writer, затрагивающий одновременно leg и non-leg channels (например `set_all_servos`), считается конфликтующим и блокируется целиком;
- `SAFETY` может preempt текущего владельца и выполнить аварийную запись;
- остальные 16 каналов этот gate не ограничивает.

**Обязательный способ интеграции:** `with ownership.write_guard(owner, channels):` должен охватывать и изменение command/target state, и отправку соответствующего servo frame. Нельзя делать только предварительный `authorize_write()` перед записью: между проверкой и мутацией возможна гонка. Весь код, который пишет leg channels, должен пройти через одну точку контроля.

Рекомендуемая таблица идентичностей после полного аудита:
- `PPO` — единственный владелец ног в режиме RL;
- `MANUAL` — ручное управление;
- `ANIMATION` / `BEHAVIOR` — только после явного получения lease, не параллельно с PPO;
- `VOICE` / `EMOTION` — позы, содержащие leg channels, отклоняются при чужом lease;
- `SAFETY` — аварийное отключение/безопасная команда с немедленным отзывом lease.

Приоритеты между обычными владельцами не используются: только один lease. Переключение режима выполняется через release/claim, а не через скрытое вытеснение. До runtime-интеграции это архитектурная политика, не гарантия фактической блокировки сервера.

## 2. IMU 10 → 50 Гц

Файл: `modules/imu_rate_adapter.py`

- Приём каждого `imu_contacts` требует монотонно возрастающий `ts_ms`.
- Отдельно сохраняется локальное время получения на `time.monotonic()`: оно используется для freshness, чтобы не смешивать часы ESP32 и сервера.
- 50 Гц control tick использует zero-order sample-and-hold: один физический sample может быть выдан до пяти последовательных 20-мс тиков при номинальных 10 Гц.
- Каждый tick возвращает `sample_ts_ms`, `age_ms`, `held`, `valid` и `reason`.
- Порог stale по умолчанию: 250 мс (настраиваемая константа). После него `valid=false`, `reason=stale`.
- До первого sample возвращается `valid=false`, а значения остаются `None`; нули не подставляются.
- Векторные значения не интерполируются и не меняют frame/sign. Фильтрация и преобразование gravity convention запрещены до подтверждения sensor frame и semantics.

**Важно:** stale sample остаётся в snapshot для диагностики, но потребитель обязан не использовать его для PPO observation/action update при `valid=false`. Этот модуль не решает частоту кнопок контакта и не доказывает совместимость IMU semantics с обучающей средой.

## 3. Границы и следующий шаг

Production PPO adapter всё ещё заблокирован: недоступные joint position/velocity и lateral velocity не синтезируются; source provenance checkpoint не доказан; gravity frame/sign не подтверждён. Не загружать PPO и не менять checkpoint в рамках этих модулей.

Перед включением gate в сервер:
1. получить полный `AI-Robot-Server-dev`;
2. инвентаризировать все direct setters, animations, emotion/voice, manual, smooth-return и emergency paths;
3. провести их через один write boundary;
4. добавить async/concurrency tests на реальном dispatcher и fake websocket;
5. только после этого планировать bench validation.


## Дополнение 25.12.2026 — последующая интеграция в полный сервер

Этот документ описывает первоначальный аудит/офлайн-политику Stage 14 patch. После получения полного исходника интеграция ownership gate выполнена отдельно в `AI-Robot-Server-dev/`. См. `AI-Robot-Server-dev/docs/SERVO_OWNERSHIP_INTEGRATION_2026-12-25_RU.md`.

Не путать:
- Stage 14 patch: тестируемые offline policies и IMU telemetry additions, не являющиеся полной копией runtime.
- `AI-Robot-Server-dev/`: полный runtime, где ownership gate встроен в ServoController и основные writer paths.

Полный WebSocket runtime и физическое устройство пока не проверены.
