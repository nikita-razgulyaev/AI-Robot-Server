import asyncio
import unittest

from modules.servo_controller import ServoController
from modules.leg_servo_ownership import LEG_SERVO_IDS, OwnershipError


class ServoOwnershipIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.servos = ServoController()

    async def test_device_state_does_not_replace_server_target_or_claim_encoder_feedback(self):
        target = [90] * 22
        target[7] = 115
        self.assertTrue(self.servos.set_all_servos(target, notify=False))
        reported = [90] * 22
        reported[7] = 105
        self.servos.apply_device_state(reported)

        self.assertEqual(self.servos.current_angles[7], 105)
        self.assertEqual(self.servos.target_angles[7], 115)
        # This API only carries firmware command/interpolation state; it does
        # not expose an encoder measurement object for PPO observations.

    async def test_unleased_legacy_commands_remain_compatible(self):
        self.assertTrue(self.servos.set_servo(7, 101))
        frame = [90] * 22
        frame[8] = 102
        self.assertTrue(self.servos.set_all_servos(frame))
        self.assertEqual(self.servos.current_angles[7], 90)
        self.assertEqual(self.servos.current_angles[8], 102)

    async def test_ppo_lease_blocks_single_and_full_frame_writers(self):
        self.servos.leg_ownership.claim("PPO")
        before = self.servos.current_angles.copy()

        self.assertFalse(self.servos.set_servo(7, 120, owner="MANUAL"))
        # Non-leg channels remain writable under the leg-only lease.
        self.assertTrue(self.servos.set_servo(0, 120, owner="MANUAL"))
        self.assertFalse(self.servos.set_all_servos([120] * 22, owner="ANIMATION"))
        self.assertEqual(
            [self.servos.current_angles[i] for i in sorted(LEG_SERVO_IDS)],
            [before[i] for i in sorted(LEG_SERVO_IDS)],
        )

    async def test_ppo_owner_can_write_only_under_its_lease(self):
        self.servos.leg_ownership.claim("PPO")
        frame = [90] * 22
        frame[7], frame[8], frame[9] = 101, 102, 103
        frame[11], frame[12], frame[13] = 111, 112, 113

        self.assertTrue(self.servos.set_all_servos(frame, owner="PPO"))
        self.assertEqual([self.servos.current_angles[i] for i in sorted(LEG_SERVO_IDS)],
                         [101, 102, 103, 111, 112, 113])

    async def test_safety_preempts_ppo_and_can_issue_full_frame(self):
        self.servos.leg_ownership.claim("PPO")
        await self.servos.emergency_stop()
        self.assertEqual(self.servos.leg_ownership.snapshot().owner, "SAFETY")
        self.assertFalse(self.servos.set_servo(7, 120, owner="MANUAL"))
        self.assertEqual(self.servos.current_angles, [90] * 22)

    async def test_expired_lease_releases_writers(self):
        now = [10.0]
        from modules.leg_servo_ownership import LegServoOwnership
        gate = LegServoOwnership(lease_seconds=0.1, clock=lambda: now[0])
        self.servos.leg_ownership = gate
        gate.claim("PPO")
        now[0] += 0.11
        self.assertTrue(self.servos.set_servo(7, 99, owner="MANUAL"))

    async def test_competing_websocket_style_commands_are_serially_gated(self):
        self.servos.leg_ownership.claim("PPO")

        async def manual_ws_command():
            return self.servos.set_all_servos([130] * 22, owner="MANUAL")

        async def animation_ws_command():
            return self.servos.set_all_servos([140] * 22, owner="ANIMATION")

        async def ppo_tick():
            frame = [90] * 22
            frame[7] = 105
            return self.servos.set_all_servos(frame, owner="PPO")

        results = await asyncio.gather(
            manual_ws_command(), animation_ws_command(), ppo_tick()
        )
        self.assertEqual(results, [False, False, True])
        self.assertEqual(self.servos.current_angles[7], 105)
        self.assertEqual(self.servos.leg_ownership.stats()["denials"], 2)

    async def test_wing_flap_partial_writer_does_not_touch_ppo_legs(self):
        from modules.wing_flap import WingFlapController
        emitted = []

        async def callback(changes):
            emitted.append(changes)

        wing = WingFlapController(self.servos, lambda: callback)
        self.servos.leg_ownership.claim("PPO")
        before_legs = [self.servos.current_angles[i] for i in sorted(LEG_SERVO_IDS)]

        await wing._emit(35)

        self.assertEqual(self.servos.current_angles[0], 35)
        self.assertEqual(self.servos.current_angles[3], 35)
        self.assertEqual(
            [self.servos.current_angles[i] for i in sorted(LEG_SERVO_IDS)],
            before_legs,
        )
        self.assertEqual(emitted, [{0: 35, 3: 35}])

    async def test_animation_lease_heartbeats_past_initial_timeout(self):
        frames = [
            {"time": 0, "servos": [90] * 22},
            {"time": 650, "servos": [91] * 22},
        ]
        ok = await self.servos.play_motion(frames, owner="BEHAVIOR")
        self.assertTrue(ok)
        self.assertIsNone(self.servos.leg_ownership.snapshot().owner)
        self.assertEqual(self.servos.current_angles[7], 91)

    async def test_release_allows_next_command_owner(self):
        self.servos.leg_ownership.claim("PPO")
        self.assertTrue(self.servos.leg_ownership.release("PPO"))
        self.assertTrue(self.servos.set_servo(7, 100, owner="MANUAL"))


if __name__ == "__main__":
    unittest.main()
