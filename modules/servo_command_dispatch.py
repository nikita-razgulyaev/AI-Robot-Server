"""Низкоуровневая диспетчеризация ручных servo-команд через ownership gate."""
from __future__ import annotations


def dispatch_servo_command(servos, command: dict) -> dict:
    command_type = command.get("type")
    if command_type == "servo":
        accepted = servos.set_servo(
            command["id"], command["angle"], owner="MANUAL"
        )
        return {
            "status": "ok" if accepted else "rejected",
            "servo": command["id"],
            "angle": command["angle"],
            "reason": None if accepted else "leg_servo_owned_by_another_controller",
        }
    if command_type == "servo_multi":
        accepted = servos.set_all_servos(
            command["angles"], owner="MANUAL"
        )
        return {
            "status": "ok" if accepted else "rejected",
            "angles": command["angles"],
            "reason": None if accepted else "leg_servo_owned_by_another_controller",
        }
    return {"status": "error", "message": f"Unsupported servo command: {command_type}"}
