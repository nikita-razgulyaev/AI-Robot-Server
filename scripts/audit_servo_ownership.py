#!/usr/bin/env python3
"""Static guardrail audit for complete-server servo ownership integration."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
servo = (ROOT / "modules/servo_controller.py").read_text(encoding="utf-8")
brain = (ROOT / "modules/robot_brain.py").read_text(encoding="utf-8")
ws = (ROOT / "websocket_server.py").read_text(encoding="utf-8")
wing = (ROOT / "modules/wing_flap.py").read_text(encoding="utf-8")
dispatch = (ROOT / "modules/servo_command_dispatch.py").read_text(encoding="utf-8")

checks = {
    "set_servo uses ownership write_guard": "write_guard(owner, [servo_id])" in servo,
    "set_all_servos uses ownership write_guard": "write_guard(owner, range(22))" in servo,
    "animation/motion acquire owner leases": "self.leg_ownership.claim(owner)" in servo,
    "animation/motion heartbeat before frames": "self._refresh_owner_lease(owner)" in servo,
    "SAFETY owner has a timed hold": "safety_hold_seconds" in (ROOT / "modules/leg_servo_ownership.py").read_text(encoding="utf-8"),
    "manual servo commands use shared dispatcher": "dispatch_servo_command(self.servos, command)" in brain,
    "vision does not mutate full servo state arrays": "self.servos.current_angles[i] = angle" not in brain and "self.servos.target_angles[i] = angle" not in brain,
    "vision websocket path filters protected leg channels": "delta = {key: value for key, value in delta.items() if int(key) not in protected}" in ws,
    "manual single-servo websocket send is partial": "broadcast_servo_partial_if_generation(" in ws,
    "manual websocket broadcasts recheck ownership generation": "broadcast_servo_state_if_generation(" in ws and "broadcast_servo_partial_if_generation(" in ws,
    "wing flap uses per-channel writes": "self._servos.set_servo(ch, wing_deg" in wing,
    "wing flap uses partial frame callback": "await on_frame(changed)" in wing,
    "manual dispatcher propagates rejected writes": '"status": "ok" if accepted else "rejected"' in dispatch,
    "device_state does not overwrite server target angles": "def apply_device_state" in servo and "self.target_angles = clamped.copy()" not in servo.split("def apply_device_state", 1)[1].split("async def smooth_return_to_default", 1)[0],
}

failed = [name for name, ok in checks.items() if not ok]
for name, ok in checks.items():
    print(("PASS" if ok else "FAIL") + " " + name)
print(f"\n{len(checks)-len(failed)}/{len(checks)} ownership checks passed")
if failed:
    sys.exit(1)
