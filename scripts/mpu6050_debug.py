#!/usr/bin/env python3
"""
Минимальный WebSocket-сервер для отладки MPU6050 / imu_contacts с ESP32-совы.

Робот (arduino-owl-model) подключается к ws://<IP_ПК>:8765/ws
и шлёт сообщения type=imu_contacts / sensor.

Запуск:
    python mpu6050_debug.py
    # или с другим портом/хостом:
    python mpu6050_debug.py --host 0.0.0.0 --port 8765

Зависимости: pip install websockets
Не поднимает FastAPI, панель, LLM, TTS и прочий сервер.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
import time
from datetime import datetime
from typing import Any, Dict, Optional

try:
    import websockets
    from websockets.server import serve
except ImportError:
    print("Нужен пакет websockets:  pip install websockets", file=sys.stderr)
    sys.exit(1)


# ---------- форматирование ----------

def _fmt_vec3(v: Any, precision: int = 3) -> str:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        return str(v)
    try:
        return f"[{float(v[0]):+.{precision}f}, {float(v[1]):+.{precision}f}, {float(v[2]):+.{precision}f}]"
    except (TypeError, ValueError):
        return str(v)


def print_imu(data: Dict[str, Any], client: str) -> None:
    ts = data.get("ts_ms")
    now = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    gyro = data.get("gyro_rad_s")
    grav = data.get("gravity_body")
    accel = data.get("accel_g")
    lf = data.get("left_foot")
    rf = data.get("right_foot")
    feet = data.get("foot_contacts")
    if feet is not None and (lf is None or rf is None):
        if isinstance(feet, (list, tuple)) and len(feet) >= 2:
            lf, rf = bool(feet[0]), bool(feet[1])

    line = (
        f"{now}  [{client}]  "
        f"accel_g={_fmt_vec3(accel, 2)}  "
        f"gyro_rad/s={_fmt_vec3(gyro, 3)}  "
        f"grav={_fmt_vec3(grav, 2)}  "
        f"feet L={int(bool(lf))} R={int(bool(rf))}"
    )
    if ts is not None:
        line += f"  ts_ms={ts}"
    print(line, flush=True)


def print_sensor(data: Dict[str, Any], client: str) -> None:
    now = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    lf = data.get("left_foot", data.get("paw"))
    rf = data.get("right_foot", data.get("wing"))
    print(f"{now}  [{client}]  sensor  left_foot={lf}  right_foot={rf}", flush=True)


# ---------- обработчик ----------

async def handle_client(websocket) -> None:
    peer = websocket.remote_address
    client = f"{peer[0]}:{peer[1]}" if peer else "unknown"
    print(f"\n✅ Подключился: {client}", flush=True)

    try:
        async for raw in websocket:
            if isinstance(raw, bytes):
                # бинарные кадры (видео/аудио) — игнорируем в debug
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                print(f"⚠️  [{client}] не JSON: {raw[:120]!r}", flush=True)
                continue

            msg_type = data.get("type")
            if msg_type == "imu_contacts":
                print_imu(data, client)
            elif msg_type == "sensor":
                print_sensor(data, client)
            elif msg_type in ("ping", "pong"):
                # отвечаем pong, чтобы клиент не отваливался
                if msg_type == "ping":
                    await websocket.send(json.dumps({"type": "pong", "timestamp": data.get("timestamp")}))
            elif msg_type == "audio_mode":
                # робот шлёт audio_mode при коннекте — отвечаем тем же
                await websocket.send(json.dumps({
                    "type": "audio_mode",
                    "input_mode": "off",
                    "output_mode": "off",
                }))
            elif msg_type == "hello":
                print(f"   [{client}] hello client={data.get('client')}", flush=True)
            elif msg_type == "device_state":
                print(f"   [{client}] device_state (углы/подсветка) — пропуск", flush=True)
            else:
                # остальные типы просто логируем кратко
                print(f"   [{client}] type={msg_type}", flush=True)

    except websockets.exceptions.ConnectionClosed as e:
        print(f"❌ Отключился: {client}  code={e.code} reason={e.reason!r}", flush=True)
    except Exception as e:
        print(f"❌ Ошибка с {client}: {e}", flush=True)
        raise
    finally:
        print(f"🔚 Соединение закрыто: {client}", flush=True)


async def main(host: str, port: int) -> None:
    print("=" * 60)
    print("  MPU6050 / imu_contacts debug server")
    print(f"  Слушаю ws://{host}:{port}/ws  (и любой path)")
    print("  Подключите робота: SERVER_HOST = IP этого ПК, SERVER_PORT =", port)
    print("  Ctrl+C — выход")
    print("=" * 60, flush=True)

    # path не важен: websockets 12+ принимает любой path по умолчанию
    async with serve(handle_client, host, port, ping_interval=20, ping_timeout=20):
        stop = asyncio.Future()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set_result, None)
            except NotImplementedError:
                # Windows
                pass
        await stop


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Минимальный WS-сервер для отладки MPU6050")
    parser.add_argument("--host", default="0.0.0.0", help="Адрес прослушивания (по умолчанию 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8765, help="Порт (по умолчанию 8765)")
    args = parser.parse_args()
    try:
        asyncio.run(main(args.host, args.port))
    except KeyboardInterrupt:
        print("\nОстановлено.", flush=True)
