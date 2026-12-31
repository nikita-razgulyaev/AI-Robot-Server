import asyncio
import unittest

from modules.servo_controller import ServoController
from modules.servo_command_dispatch import dispatch_servo_command


class FakeWebSocket:
    def __init__(self):
        self.sent = []

    async def send_json(self, payload):
        self.sent.append(payload)


class WebSocketServoDispatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.servos = ServoController()

    async def test_competing_websocket_commands_cannot_override_ppo(self):
        self.servos.leg_ownership.claim("PPO")
        ws_manual = FakeWebSocket()
        ws_animation = FakeWebSocket()

        async def send_command(ws, command):
            result = dispatch_servo_command(self.servos, command)
            await ws.send_json(result)
            return result

        manual = {"type": "servo", "id": 7, "angle": 125}
        animation_pose = {"type": "servo_multi", "angles": [125] * 22}

        results = await asyncio.gather(
            send_command(ws_manual, manual),
            send_command(ws_animation, animation_pose),
        )

        self.assertEqual([r["status"] for r in results], ["rejected", "rejected"])
        self.assertEqual(self.servos.current_angles[7], 90)
        self.assertEqual(ws_manual.sent[0]["reason"], "leg_servo_owned_by_another_controller")
        self.assertEqual(ws_animation.sent[0]["reason"], "leg_servo_owned_by_another_controller")

    async def test_non_leg_websocket_servo_command_remains_available(self):
        self.servos.leg_ownership.claim("PPO")
        result = dispatch_servo_command(
            self.servos, {"type": "servo", "id": 0, "angle": 110}
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(self.servos.current_angles[0], 110)
        self.assertEqual(self.servos.current_angles[7], 90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
