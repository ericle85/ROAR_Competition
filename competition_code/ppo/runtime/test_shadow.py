import unittest

import numpy as np

from shadow import Controller, decode_action


def sensor_state(controller):
    native = controller.reference.state
    rpy = np.deg2rad([native[5], -native[3], -native[4]])
    return np.array([native[0], -native[1], native[2],
                     native[6], -native[7], native[8],
                     *rpy, native[13], -native[14], -native[15]])


class ControllerTest(unittest.TestCase):
    def test_student_action_decoding(self):
        for prediction, expected in (((2., .99, -1.), (1., 1., 0., False)),
                                     ((-.5, -.5, -1.), (-.5, 0., .5, False)),
                                     ((0., .01, -1.), (0., 0., 0., False)),
                                     ((0., 0., 1.), (0., 1., 1., True))):
            with self.subTest(prediction=prediction):
                action = decode_action(np.array(prediction))
                self.assertEqual(tuple(action[key] for key in ("steer", "throttle", "brake", "reverse")), expected)

    def controller(self):
        controller = Controller()
        self.addCleanup(controller.twin.close)
        self.addCleanup(controller.reference.close)
        return controller

    def test_synced_policy_ignores_sensor_roundoff(self):
        normal, rounded = self.controller(), self.controller()
        for _ in range(30):
            state = sensor_state(normal)
            perturbed = state.copy()
            perturbed[9:] = np.deg2rad(np.rad2deg(perturbed[9:]).astype(np.float32).astype(np.float64))
            self.assertEqual(normal.step(state, False), rounded.step(perturbed, False))
            self.assertTrue(normal.synced and rounded.synced)

    def test_uses_measured_state_after_a_jump(self):
        controller = self.controller()
        controller.step(sensor_state(controller), False)
        state = sensor_state(controller)
        state[0] += 20
        controller.step(state, False)
        self.assertFalse(controller.synced)
        self.assertEqual(controller.previous_position[0, 0], state[0])


if __name__ == "__main__":
    unittest.main()
