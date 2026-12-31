"""Stage 14: буфер последнего кадра IMU/контактов стоп + CSV-лог + health."""
from __future__ import annotations

import csv
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "imu_contacts.csv"
_MAG_LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "magnetometer_raw.csv"

try:
    from modules.imu_health import ImuHealthMonitor
    _HAS_HEALTH = True
except ImportError:
    _HAS_HEALTH = False


class ImuContactsState:
    def __init__(self) -> None:
        self.ts_ms: Optional[int] = None
        self.gyro_rad_s: List[float] = [0.0, 0.0, 0.0]
        self.gravity_body: List[float] = [0.0, 0.0, 1.0]
        self.accel_g: List[float] = [0.0, 0.0, 1.0]
        self.mag_raw: List[int] = [0, 0, 0]
        self.mag_valid: bool = False
        self.mag_overflow: bool = False
        self.mag_chip_id: Optional[int] = None
        self.mag_ts_ms: Optional[int] = None
        self.mag_age_ms: Optional[int] = None
        self.left_foot: bool = False
        self.right_foot: bool = False
        self.valid: bool = False
        self._log_enabled = True
        self._init_log()
        self.health = ImuHealthMonitor() if _HAS_HEALTH else None

    def _init_log(self) -> None:
        try:
            _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            if not _LOG_PATH.exists():
                with open(_LOG_PATH, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([
                        "timestamp_ms",
                        "gx", "gy", "gz",
                        "grav_x", "grav_y", "grav_z",
                        "ax", "ay", "az",
                        "left_foot", "right_foot",
                    ])
            logger.info(f"Журнал IMU/contacts: {_LOG_PATH}")
            if not _MAG_LOG_PATH.exists():
                with open(_MAG_LOG_PATH, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([
                        "timestamp_ms", "mag_x_raw", "mag_y_raw", "mag_z_raw",
                        "mag_valid", "mag_overflow", "mag_chip_id", "mag_ts_ms", "mag_age_ms",
                    ])
            logger.info(f"Журнал магнитометра: {_MAG_LOG_PATH}")
        except Exception as e:
            self._log_enabled = False
            logger.warning(f"Не удалось создать журнал IMU: {e}")

    def update_from_message(self, data: Dict[str, Any]) -> None:
        """Принять type=imu_contacts или sensor с left_foot/right_foot."""
        now_ms = int(time.time() * 1000)
        self.ts_ms = int(data.get("ts_ms") or now_ms)

        def _vec3(key: str, default: List[float]) -> List[float]:
            raw = data.get(key)
            if isinstance(raw, (list, tuple)) and len(raw) == 3:
                try:
                    return [float(raw[0]), float(raw[1]), float(raw[2])]
                except (TypeError, ValueError):
                    pass
            return list(default)

        if "gyro_rad_s" in data:
            self.gyro_rad_s = _vec3("gyro_rad_s", self.gyro_rad_s)
        if "gravity_body" in data:
            self.gravity_body = _vec3("gravity_body", self.gravity_body)
        if "accel_g" in data:
            self.accel_g = _vec3("accel_g", self.accel_g)
        elif "accel_mps2" in data:
            raw = data.get("accel_mps2")
            if isinstance(raw, (list, tuple)) and len(raw) == 3:
                try:
                    self.accel_g = [float(raw[0]) / 9.81, float(raw[1]) / 9.81, float(raw[2]) / 9.81]
                except (TypeError, ValueError):
                    pass

        if "mag_raw" in data:
            raw_mag = data.get("mag_raw")
            if isinstance(raw_mag, (list, tuple)) and len(raw_mag) == 3:
                try:
                    self.mag_raw = [int(raw_mag[0]), int(raw_mag[1]), int(raw_mag[2])]
                except (TypeError, ValueError):
                    pass
        if "mag_valid" in data:
            self.mag_valid = bool(data["mag_valid"])
        if "mag_overflow" in data:
            self.mag_overflow = bool(data["mag_overflow"])
        if "mag_chip_id" in data:
            try:
                self.mag_chip_id = int(data["mag_chip_id"])
            except (TypeError, ValueError):
                self.mag_chip_id = None
        if "mag_ts_ms" in data:
            try:
                self.mag_ts_ms = int(data["mag_ts_ms"])
            except (TypeError, ValueError):
                self.mag_ts_ms = None
        if "mag_age_ms" in data:
            try:
                self.mag_age_ms = int(data["mag_age_ms"])
            except (TypeError, ValueError):
                self.mag_age_ms = None

        feet = data.get("foot_contacts")
        if isinstance(feet, (list, tuple)) and len(feet) >= 2:
            self.left_foot = bool(feet[0])
            self.right_foot = bool(feet[1])
        if "left_foot" in data:
            self.left_foot = bool(data["left_foot"])
        if "right_foot" in data:
            self.right_foot = bool(data["right_foot"])

        if "gyro_rad_s" in data or "gravity_body" in data:
            self.valid = True

        if self.health is not None:
            self.health.on_sample(self.ts_ms)

        self._append_csv()
        self._append_mag_csv()

    def update_feet_only(self, left_foot: bool, right_foot: bool) -> None:
        self.left_foot = left_foot
        self.right_foot = right_foot
        self.ts_ms = int(time.time() * 1000)
        self._append_csv()

    def _append_csv(self) -> None:
        if not self._log_enabled:
            return
        try:
            with open(_LOG_PATH, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    self.ts_ms or int(time.time() * 1000),
                    *self.gyro_rad_s,
                    *self.gravity_body,
                    *self.accel_g,
                    int(self.left_foot),
                    int(self.right_foot),
                ])
        except Exception as e:
            logger.debug(f"IMU CSV write error: {e}")

    def _append_mag_csv(self) -> None:
        if not self._log_enabled:
            return
        try:
            with open(_MAG_LOG_PATH, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    self.ts_ms or int(time.time() * 1000),
                    *self.mag_raw,
                    int(self.mag_valid),
                    int(self.mag_overflow),
                    self.mag_chip_id if self.mag_chip_id is not None else "",
                    self.mag_ts_ms if self.mag_ts_ms is not None else "",
                    self.mag_age_ms if self.mag_age_ms is not None else "",
                ])
        except Exception as e:
            logger.debug(f"Magnetometer CSV write error: {e}")

    def snapshot(self) -> dict:
        out = {
            "ts_ms": self.ts_ms,
            "gyro_rad_s": list(self.gyro_rad_s),
            "gravity_body": list(self.gravity_body),
            "accel_g": list(self.accel_g),
            "mag_raw": list(self.mag_raw),
            "mag_valid": self.mag_valid,
            "mag_overflow": self.mag_overflow,
            "mag_chip_id": self.mag_chip_id,
            "mag_ts_ms": self.mag_ts_ms,
            "mag_age_ms": self.mag_age_ms,
            "left_foot": self.left_foot,
            "right_foot": self.right_foot,
            "foot_contacts": [self.left_foot, self.right_foot],
            "valid": self.valid,
        }
        if self.health is not None:
            out["health"] = self.health.as_dict()
        return out

    def health_dict(self) -> Optional[dict]:
        if self.health is None:
            return None
        return self.health.as_dict()


imu_contacts_state = ImuContactsState()
