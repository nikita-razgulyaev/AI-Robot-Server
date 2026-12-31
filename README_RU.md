# Server patch: imu_contacts + left_foot/right_foot

Скопировать в корень AI-Robot-Server-dev:

- `websocket_server.py` → корень
- `modules/imu_contacts_log.py` → modules/
- `modules/behavior.py` → modules/
- `modules/servo_controller.py` → modules/ (Stage 14 Command/Measurement + CSV 22 каналов)

Лог IMU: `logs/imu_contacts.csv` после первого сообщения с платы.


## Инструкции ИИ и интеграция PPO

Перед изменением сервера прочитать `AI_WORK_INSTRUCTIONS_RU.md` в этой папке и общий `../AI_WORK_INSTRUCTIONS_RU.md`. Текущий патч принимает IMU/контакты и отправляет команды сервоприводов; наличие завершённого PPO inference adapter для observation 52/action 10 не подтверждено. См. `../PROJECT_STATUS_RU.md`.
