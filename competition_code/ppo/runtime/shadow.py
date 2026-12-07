import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from RoarSim import SimBatch
from monza_env.action_parser import SteeringBlend
from monza_env.batch import BatchMonzaEnv
from monza_env.env import MonzaEnv, default_paths


assets = Path(__file__).resolve().parent.parent
reverse_brake = -2.0
grid = np.array(list(product(
    (-1, -.5, -.25, -.1, 0, .1, .25, .5, 1),
    (reverse_brake, -1, -.5, 0, .5, 1),
)), dtype=np.float32)
stats = json.loads((assets / "BOOK_KEEPING_VARS.json").read_text())["obs_running_stats"]
mean = np.array(stats["mean"], dtype=np.float32)
variance = np.asarray(stats["var"], dtype=np.float64) / (stats["count"] - 1)
std = np.sqrt(np.where(variance == 0, 1, variance)).astype(np.float32)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
layers = [layer for width in (mean.size, 512, 512, 512)
          for layer in (nn.Linear(width, 512), nn.ReLU())]
model = nn.Sequential(*layers, nn.Linear(512, len(grid)), nn.Softmax(dim=-1)).eval()
weights = torch.load(assets / "PPO_POLICY.pt", map_location="cpu", weights_only=True)
model.load_state_dict({name.removeprefix("model."): value for name, value in weights.items()})


def tune_controls(controls):
    steer, drive = controls.T
    steer[:] = np.copysign(np.abs(steer) ** .8364, steer) * .9901
    throttle = drive > 0
    drive[throttle] = (drive[throttle] * 1.0011) ** .9609
    braking = (drive < 0) & (drive > reverse_brake)
    drive[braking] = -((-drive[braking]) ** 1.1492).astype(np.float64) * 1.006
    return controls


TRAJECTORY_CENTERS = np.array((900.0, 951.0, 1000.0, 1070.0, 5350.0, 5410.0, 5468.0, 5515.0, 5575.0, 1350.0, 1500.0, 1690.0, 2660.0, 2785.0, 2890.0, 3795.0, 3875.0, 3980.0))
TRAJECTORY_WIDTHS = np.array((25.0, 30.0, 27.0, 33.0, 28.0, 35.0, 25.0, 24.0, 24.0, 75.0, 70.0, 55.0, 65.0, 55.0, 55.0, 65.0, 55.0, 70.0))
TRAJECTORY = np.array([
    [0.0, 0.0, 0.12132177577646117, 0.0, 0.002590842058422957],
    [0.026533606300394082, -0.05778612166062684, 0.0, 0.08449138041260161, 0.0],
    [0.012460278898431452, 0.0, -0.06038660477245533, 0.0, 0.0],
    [-0.00464155865366933, 0.0, 0.0410647531137264, 0.0, 0.0],
    [-0.12, 0.005248176991982229, 0.09779919661386928, -0.1805865933224184, 0.07304760313461947],
    [-0.015291526697771032, 0.0, 0.05049863946282156, -0.22424729572538546, 0.028836719563511144],
    [0.0221915162517938, 0.0, -0.08200005053171917, 0.04812910949164035, 0.07749732115941663],
    [0.06742146817391682, 0.0, -0.2748238106985925, -0.024642065586841948, -0.06059669005612101],
    [-0.019387091439777793, 0.17636329467254258, -0.012880398599889653, -0.014748827657525748, 0.0],
    [0.0, -0.009492717614672658, -0.1970675431841166, 0.0, -0.03544933496768769],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.11199999999999999, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.01917577159380659, 0.0, -0.07809418872153481, 0.0, 0.06488285550570984],
    [0.043066452622691, 0.042496218088598825, 0.0, 0.0, 0.0],
    [0.04064995181088479, 0.0, 0.0, -0.11783367856865501, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
])


def trajectory_basis(progress):
    distance = np.asarray(progress)[..., None]
    return np.maximum(0., 1. - ((distance - TRAJECTORY_CENTERS) / TRAJECTORY_WIDTHS) ** 2) ** 2


class Controller:
    def __init__(self):
        self.blend = SteeringBlend(grid, .3629)
        self.twin = SimBatch(default_paths(), 2, 1)
        self.reference, self.shadow = self.twin.sims
        for _ in range(20):
            self.reference.frame(0.0, 1.0, 0.0, False, True)
        self.indices = np.array([0,1])
        self.env = MonzaEnv(paths=("carla",))
        self.batch = BatchMonzaEnv(1, 1, 123, env=self.env, simulator=lambda *_: None)
        tangent = np.asarray(self.env.tangents)
        normals = np.column_stack((-tangent[:, 1], tangent[:, 0], np.zeros(len(tangent))))
        lateral = trajectory_basis(self.env.progress_arc[:-1]) @ TRAJECTORY[:, 1]
        self.env.course_points = self.env.course_points + (lateral[:, None] * normals)[:, None, :]
        self.batch.course_delta = np.roll(self.env.course_points, -1, axis=0) - self.env.course_points
        self.distance_scale = self.batch.distance_scale.copy()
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
            preview, _, brake, pickup, turn = trajectory_basis(self.progress.item()) @ TRAJECTORY
            phase = np.clip((self.progress.item() - 5535.) / 95., 0., 1.)
            preview_scale = 1. - .08 * np.sin(np.pi * phase)**2
            self.batch.distance_scale = self.distance_scale * preview_scale * (1. + preview)
            speed = np.linalg.norm(v, axis=1)
            obs = self.batch.observe_sophy(p, yaw, v, angular, speed, np.array([hit]),
                                           self.previous_velocity, self.progress, self.controls)
            obs = np.column_stack((obs,tires[None,:]))
            probabilities = model(torch.from_numpy(np.clip((obs-mean)/std,-5,5))).numpy()
            blended = self.blend(probabilities, probabilities.argmax(axis=1))
            steer, drive = tune_controls(blended)[0]
            if drive > -1.99:
                drive = np.clip(drive + brake * max(-drive, 0.) + pickup * (1. - abs(drive)), -1., 1.)
                steer *= 1. + turn
            reverse = bool(drive <= reverse_brake)
            control = np.array([np.clip(steer*1.405,-1,1),
                                1. if reverse else min(1.,max(drive,0)*1.045),
                                1. if reverse else min(1.,max(-drive,0)*1.065)],dtype=np.float32)
            self.controls[0] = control
            steer,throttle,brake = map(float,control)
            action = dict(steer=steer, throttle=throttle, brake=brake, hand_brake=0., reverse=reverse)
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
