import unittest

from google.protobuf.message import DecodeError

from policy_wire import HEADER, decode_action, decode_state, encode_action, encode_state, frame, frame_size


class PolicyWireTest(unittest.TestCase):
    def test_state_preserves_precision_and_collision(self):
        state = [1.000000000000001, -0.0, *range(10)]
        values, hit = decode_state(encode_state(state, True))
        self.assertEqual(list(values), state)
        self.assertTrue(hit)

    def test_invalid_state(self):
        for state in ([float("nan")] * 12, [float("inf")] * 12, [1e6 + 1] * 12, [0] * 11):
            with self.subTest(state=state), self.assertRaises(ValueError):
                decode_state(encode_state(state, False))
        with self.assertRaises(DecodeError):
            decode_state(b"\x0a")

    def test_action_preserves_optional_gear_and_reverse(self):
        controls = dict(steer=-0.125, throttle=0.5, brake=0.0, hand_brake=0.0, reverse=False)
        for action in (None, controls, dict(controls, reverse=True, target_gear=0)):
            with self.subTest(action=action):
                self.assertEqual(decode_action(encode_action(action)), action)
        with self.assertRaises(ValueError):
            encode_action(dict(controls, brake=float("nan")))

    def test_frame_length_is_bounded(self):
        packet = frame(b"abc")
        self.assertEqual(frame_size(packet[:HEADER.size]), 3)
        self.assertEqual(packet[HEADER.size:], b"abc")
        with self.assertRaises(ValueError):
            frame_size(HEADER.pack(4097))
