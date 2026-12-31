import unittest

from modules.imu_contacts_log import ImuContactsState


class MagnetometerTelemetryTests(unittest.TestCase):
    def test_mag_fields_are_kept_separate_from_imu_validity(self):
        state = ImuContactsState()
        state.update_from_message({
            "ts_ms": 123456,
            "gyro_rad_s": [0.1, 0.2, 0.3],
            "gravity_body": [0.0, 0.0, 1.0],
            "mag_raw": [-123, 456, -789],
            "mag_valid": True,
            "mag_overflow": False,
            "mag_chip_id": 0x80,
            "mag_ts_ms": 123450,
            "mag_age_ms": 6,
        })
        snap = state.snapshot()
        self.assertTrue(snap["valid"])
        self.assertEqual(snap["mag_raw"], [-123, 456, -789])
        self.assertTrue(snap["mag_valid"])
        self.assertFalse(snap["mag_overflow"])
        self.assertEqual(snap["mag_chip_id"], 0x80)
        self.assertEqual(snap["mag_ts_ms"], 123450)
        self.assertEqual(snap["mag_age_ms"], 6)

    def test_mag_only_message_does_not_claim_imu_validity(self):
        state = ImuContactsState()
        state.update_from_message({
            "ts_ms": 123457,
            "mag_raw": [1, 2, 3],
            "mag_valid": True,
            "mag_chip_id": 0x80,
        })
        snap = state.snapshot()
        self.assertFalse(snap["valid"])
        self.assertTrue(snap["mag_valid"])
        self.assertEqual(snap["mag_raw"], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
