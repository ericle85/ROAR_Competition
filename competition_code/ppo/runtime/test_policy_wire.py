import unittest
from struct import error

from policy_wire import STATE, decode_action, decode_state, encode_action


class PolicyWireTest(unittest.TestCase):
    def test_state_preserves_precision_and_collision(self):
        state = [1.000000000000001, -0.0, *range(10)]
        self.assertEqual(decode_state(STATE.pack(*state, True)), (state, True))

    def test_invalid_state(self):
        for value, hit in ((float("nan"), 0), (float("inf"), 0), (1e6 + 1, 0), (0, 2)):
            with self.subTest(value=value, hit=hit), self.assertRaises(ValueError):
                decode_state(STATE.pack(value, *([0] * 11), hit))
        with self.assertRaises(error):
            decode_state(b"\x00")

    def test_action_preserves_optional_gear_and_reverse(self):
        controls = dict(steer=-0.125, throttle=0.5, brake=0.0, hand_brake=0.0, reverse=False)
        for action in (None, controls, dict(controls, reverse=True, target_gear=1)):
            with self.subTest(action=action):
                self.assertEqual(decode_action(encode_action(action)), action)
        with self.assertRaises(ValueError):
            encode_action(dict(controls, brake=float("nan")))
