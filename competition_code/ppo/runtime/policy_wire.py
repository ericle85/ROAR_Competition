from math import isfinite
from struct import Struct

STATE = Struct("<12dB")
ACTION = Struct("<B4di")
READY = b"\x01"
CONTROL_NAMES = ("steer", "throttle", "brake", "hand_brake")


def decode_state(message):
    *state, hit = STATE.unpack(message)
    if hit not in (0, 1) or not all(abs(value) <= 1e6 for value in state):
        raise ValueError("Invalid policy state")
    return state, bool(hit)


def encode_action(action):
    if action is None:
        return ACTION.pack(0, 0, 0, 0, 0, 0)
    controls = tuple(action[name] for name in CONTROL_NAMES)
    if not all(map(isfinite, controls)):
        raise ValueError("Non-finite policy action")
    flags = 1 | (2 if action["reverse"] else 0) | (4 if "target_gear" in action else 0)
    return ACTION.pack(flags, *controls, action.get("target_gear", 0))


def decode_action(message):
    flags, *controls, gear = ACTION.unpack(message)
    if flags == 0:
        return None
    if flags not in (1, 3, 5, 7) or not all(map(isfinite, controls)):
        raise ValueError("Invalid policy action")
    action = dict(zip(CONTROL_NAMES, controls), reverse=bool(flags & 2))
    return dict(action, target_gear=gear) if flags & 4 else action
