from math import isfinite
from struct import Struct

if __package__:
    from .roar_policy_pb2 import Reply, State
else:
    from roar_policy_pb2 import Reply, State

HEADER = Struct("<H")
READY = b"\x02"
CONTROL_NAMES = ("steer", "throttle", "brake", "hand_brake")


def frame_size(header):
    size, = HEADER.unpack(header)
    if size > 4096:
        raise ValueError("Oversized policy message")
    return size


def frame(message):
    return HEADER.pack(len(message)) + message


def encode_state(state, hit):
    return State(values=state, hit=hit).SerializeToString()


def decode_state(message):
    state = State.FromString(message)
    if len(state.values) != 12 or not all(abs(value) <= 1e6 for value in state.values):
        raise ValueError("Invalid policy state")
    return state.values, state.hit


def encode_action(action):
    if action is None:
        return b""
    if not all(isfinite(action[name]) for name in CONTROL_NAMES):
        raise ValueError("Non-finite policy action")
    return Reply(action=action).SerializeToString()


def decode_action(message):
    reply = Reply.FromString(message)
    if not reply.HasField("action"):
        return None
    action = reply.action
    controls = {name: getattr(action, name) for name in CONTROL_NAMES}
    if not all(map(isfinite, controls.values())):
        raise ValueError("Non-finite policy action")
    controls["reverse"] = action.reverse
    if action.HasField("target_gear"):
        controls["target_gear"] = action.target_gear
    return controls
