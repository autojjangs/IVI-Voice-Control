"""Regression tests for rule arguments and atomic simulator execution."""
import unittest
from unittest.mock import Mock

from rule_planner import interpret
from server import Vehicle


class RulePlannerTests(unittest.TestCase):
    def setUp(self):
        self.vehicle = Vehicle()

    def preview(self, text, *ranked_ids):
        search = Mock(side_effect=[
            {"candidates": [{"id": key} for key in ranking.split()]}
            for ranking in ranked_ids
        ])
        result = interpret(text, self.vehicle.snapshot(), search)
        return self.vehicle.decision(result["decision"])

    def test_volume(self):
        for text, expected in [
            ("음량 좀 줄여 줘", 9), ("볼륨 좀 올려", 15), ("볼륨을 8로 맞춰", 8),
            ("음량을 팔만큼 올려 줘", 20), ("음량을 두 칸만 내려 줘", 10),
        ]:
            with self.subTest(text=text):
                preview = self.preview(text, "audio.volume")
                self.assertEqual(preview["resolved_actions"][0]["args"]["value"], expected)
                self.assertEqual(self.vehicle.state["audio"]["volume"], 12)

    def test_compound_plan_is_atomic(self):
        text = "에어컨 켜고 음량 줄여 줘"
        missing = self.preview(text, "climate.ac", "audio.rear_sleep")
        self.assertEqual(missing["status"], "clarify")
        self.assertNotIn("token", missing)
        preview = self.preview(text, "climate.ac", "audio.volume")
        self.assertFalse(self.vehicle.state["climate"]["ac"])
        final = self.vehicle.execute(preview["token"], True)["state"]
        self.assertTrue(final["climate"]["ac"])
        self.assertEqual(final["audio"]["volume"], 9)

    def test_oldest_tracks_current_history(self):
        self.vehicle.state["bluetooth"]["devices"][2]["last_seen_days"] = 200
        preview = self.preview("가장 오래된 블루투스 기기를 삭제해 줘", "bluetooth.forget")
        self.assertEqual(preview["resolved_actions"][0]["args"]["device_ids"], ["BT03"])
        self.vehicle.state["bluetooth"]["devices"][1]["last_seen_days"] = 200
        tied = self.preview("가장 오래된 블루투스 기기를 삭제해 줘", "bluetooth.forget")
        self.assertEqual(tied["status"], "blocked")

    def test_mismatched_device_and_missing_argument(self):
        self.assertEqual(self.preview("갤럭시 S100을 삭제해 줘", "bluetooth.forget")["status"], "clarify")
        self.assertEqual(self.preview("새 기기를 추가해 줘", "bluetooth.register")["status"], "clarify")

    def test_passenger_temperature_preserves_driver(self):
        preview = self.preview("조수석만 21도로 맞춰", "climate.driver_temp climate.passenger_temp")
        state = self.vehicle.execute(preview["token"], True)["state"]["climate"]
        self.assertEqual((state["driver_temp"], state["passenger_temp"]), (23, 21))


if __name__ == "__main__":
    unittest.main()
