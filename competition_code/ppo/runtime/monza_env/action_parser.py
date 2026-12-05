import numpy as np


def parse_action(env, action):
    steer, throttle, brake, reverse, hand_brake = np.clip(action, env.action_space.low, env.action_space.high).tolist()
    return steer, throttle, brake, reverse >= 0.5, hand_brake >= 0.5


class SteeringBlend:
    def __init__(self, action_table, radius):
        self.action_table = action_table
        steer, drive = action_table.T
        nearby = (drive[:, None] == drive) & (np.abs(steer[:, None] - steer) <= radius)
        neighborhoods = [np.flatnonzero(mask) for mask in nearby]
        width = max(map(len, neighborhoods))
        self.indices = np.array([np.pad(row, (0, width - len(row))) for row in neighborhoods])
        self.valid = np.arange(width) < np.array(list(map(len, neighborhoods)))[:, None]
        self.steering = steer[self.indices]

    def __call__(self, probabilities, actions):
        controls = self.action_table[actions]
        weights = np.take_along_axis(probabilities, self.indices[actions], axis=1) * self.valid[actions]
        total = weights.sum(axis=1)
        np.divide((weights * self.steering[actions]).sum(axis=1), total, out=controls[:, 0], where=total > 0)
        return controls
