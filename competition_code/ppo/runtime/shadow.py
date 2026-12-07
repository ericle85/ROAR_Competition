import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch
from torch import nn
from RoarSim import SimBatch
from monza_env.batch import BatchMonzaEnv
from monza_env.env import MonzaEnv, default_paths


torch.set_num_threads(1)
torch.set_num_interop_threads(1)
checkpoint = torch.load(Path(__file__).resolve().parent.parent / "STUDENT_POLICY.pt",
                        map_location="cpu", weights_only=True)
mean, std = checkpoint["center"].numpy(), checkpoint["scale"].numpy()
layers = [layer for width in (565, 512, 512, 512) for layer in (nn.Linear(width, 512), nn.ReLU())]
model = nn.Sequential(*layers, nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 3)).eval()
model.load_state_dict(checkpoint["model"])


def decode_action(prediction):
    steer, drive = np.clip(prediction[:2], -1, 1)
    if abs(drive) < .025:
        drive = 0.
    elif abs(drive) > .975:
        drive = np.sign(drive)
    reverse = bool(prediction[2] > 0)
    return dict(steer=float(steer), throttle=1. if reverse else float(max(drive, 0)),
                brake=1. if reverse else float(max(-drive, 0)), hand_brake=0., reverse=reverse)


class Controller:
    def __init__(self):
        self.twin = SimBatch(default_paths(), 2, 1)
        self.reference, self.shadow = self.twin.sims
        for _ in range(20):
            self.reference.frame(0.0, 1.0, 0.0, False, True)
        self.indices = np.array([0,1])
        self.env = MonzaEnv(paths=("carla",))
        self.batch = BatchMonzaEnv(1, 1, 123, env=self.env, simulator=lambda *_: None)
        self.tick = 0
        self.segment = None
        self.controls = np.zeros((1, 3), dtype=np.float32)
        self.previous_position = None
        self.synced = None

    @torch.inference_mode()
    def step(self, state, hit):
        x, y, z, vx, vy, vz, roll, pitch, yaw, wx, wy, wz = state
        native = self.reference.state
        p, v = np.array([[x, y, z]]), np.array([[vx, vy, vz]])
        rpy = np.deg2rad(np.array([native[5], -native[3], -native[4]]))
        synced = (tuple(p[0]) == (native[0], -native[1], native[2])
                  and tuple(v[0]) == (native[6], -native[7], native[8])
                  and np.allclose(state[6:9], rpy, rtol=0.0, atol=1e-6))
        if synced != self.synced:
            print(f"Reference synced={synced} at tick {self.tick}", flush=True)
            self.synced = synced
        if synced:
            roll, pitch, yaw = rpy
            angular = np.array([[-native[13], native[14], -native[15]]])
            hit = any(native[9:12])
        else:
            pose = (-np.rad2deg(pitch), -np.rad2deg(yaw), np.rad2deg(roll))
            self.reference.teleport((x, -y, z), pose)
            self.reference.set_linear_velocity((vx, -vy, vz))
            self.reference.set_angular_velocity(np.rad2deg([wx, -wy, -wz]))
            angular = np.array([[-wx, -wy, wz]])
        reset = self.previous_position is None or np.linalg.norm(p - self.previous_position) > 10
        if reset:
            self.shadow.reset()
        else:
            self.shadow.frame(*self.reference_action)
        tires = self.twin.tire_state(self.indices)[0 if synced else 1]
        self.shadow.teleport((x, -y, z), (-np.rad2deg(pitch), -np.rad2deg(yaw), np.rad2deg(roll)))
        self.shadow.set_linear_velocity((vx, -vy, vz))
        self.shadow.set_angular_velocity(np.rad2deg([-angular[0,0], angular[0,1], -angular[0,2]]))
        yaw = np.array([yaw])
        if reset:
            self.segment = None
            self.previous_velocity = v
            self.controls.fill(0)
        segments = self.batch.track_segments if self.segment is None else self.batch.local_segments[self.segment]
        nearest, segment, progress, offset = self.batch.project(p, segments)
        if self.segment is None or (0 < nearest.item() < 32 and
                                    offset.item() <= (float(self.env.half_widths[segment.item()]) + 10)**2):
            self.segment, self.progress = segment.item(), progress
        action = None
        if self.tick < 2:
            self.controls[0] = (0.,1.,0.)
            action = dict(steer=0., throttle=1., brake=0., hand_brake=0., reverse=self.tick==0, target_gear=1)
        else:
            speed = np.linalg.norm(v, axis=1)
            obs = self.batch.observe_sophy(p, yaw, v, angular, speed, np.array([hit]),
                                           self.previous_velocity, self.progress, self.controls)
            obs = np.column_stack((obs,tires[None,:]))
            inputs = np.clip((obs - mean) / std, -5, 5)
            action = decode_action(model(torch.from_numpy(inputs))[0].numpy())
            self.controls[0] = [action[key] for key in ("steer", "throttle", "brake")]
        if action is not None:
            self.reference_action = (action["steer"], action["throttle"], action["brake"], action["reverse"])
        self.reference.frame(*self.reference_action)
        self.previous_position, self.previous_velocity = p, v
        self.tick += 1
        return action


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if self.path != "/tick" or not 0 < n < 4096:
                raise ValueError()
            data = json.loads(self.rfile.read(n))
            state = np.asarray(data["state"], dtype=np.float64)
            hit = data["hit"]
            if state.shape != (12,) or not np.isfinite(state).all() or type(hit) is not bool:
                raise ValueError()
            if np.max(np.abs(state)) > 1e6:
                raise ValueError()
        except (KeyError, ValueError, TypeError, OverflowError):
            self.send_error(400)
            return
        out = json.dumps(controller.step(state, hit), allow_nan=False).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    controller = Controller()
    with HTTPServer(("0.0.0.0", 8766), Handler) as server:
        print("Policy ready", flush=True)
        server.serve_forever()
