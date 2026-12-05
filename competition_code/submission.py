import atexit
import json
import socket
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

assets = Path(__file__).resolve().parent / "ppo"


def start_shadow():
    image = "roar-competition-policy"
    subprocess.run(["docker", "build", "--platform", "linux/amd64", "-t", image, "-f", str(assets / "runtime" / "Dockerfile"), str(assets)], check=True)
    command = ["docker", "run", "-d", "--rm", "--platform", "linux/amd64",
               "-p", "127.0.0.1::8766", image]
    container = subprocess.check_output(command, text=True).strip()
    atexit.register(subprocess.run, ["docker", "stop", container], stdout=subprocess.DEVNULL)
    binding = subprocess.check_output(["docker", "port", container, "8766/tcp"], text=True).strip()
    port = int(binding.rsplit(":", 1)[1])
    for _ in range(100):
        logs = subprocess.run(["docker", "logs", container], capture_output=True, text=True)
        if logs.returncode:
            break
        if "Policy ready" in logs.stdout:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                    return f"http://127.0.0.1:{port}/tick"
            except OSError:
                pass
        time.sleep(0.1)
    raise RuntimeError(f"RoarSim shadow did not start: {logs.stdout}{logs.stderr}")


class RoarCompetitionSolution:
    def __init__(self, maneuverable_waypoints, vehicle, camera_sensor, location_sensor,
                 velocity_sensor, rpy_sensor, occupancy_map_sensor, collision_sensor):
        self.vehicle = vehicle
        self.location, self.velocity, self.rpy, self.collision = location_sensor, velocity_sensor, rpy_sensor, collision_sensor
        command = self.vehicle.apply_action(dict(throttle=1.0, steer=0.0, brake=0.0, hand_brake=1.0,
                                                 reverse=False, target_gear=1))
        try:
            command.send(None)
        except StopIteration:
            pass
        finally:
            command.close()

    async def initialize(self):
        self.shadow = start_shadow()

    async def step(self):
        state = [*self.location.get_last_gym_observation(), *self.velocity.get_last_gym_observation(),
                 *self.rpy.get_last_gym_observation(), *self.vehicle._wrapped.get_angular_velocity()]
        hit = any(self.collision.get_last_observation().impulse_normal)
        payload = json.dumps(dict(state=list(map(float, state)), hit=hit), allow_nan=False).encode()
        with urlopen(self.shadow, data=payload, timeout=3) as response:
            action = json.load(response)
        if action is not None:
            await self.vehicle.apply_action(action)
