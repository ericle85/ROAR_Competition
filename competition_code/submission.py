import asyncio
from pathlib import Path

from ppo.runtime.policy_wire import HEADER, READY, decode_action, encode_state, frame, frame_size

assets = Path(__file__).resolve().parent / "ppo"


async def start_shadow():
    image = "roar-competition-policy"
    build = await asyncio.create_subprocess_exec(
        "docker", "build", "--platform", "linux/amd64", "-t", image,
        "-f", str(assets / "runtime" / "Dockerfile"), str(assets))
    if await build.wait():
        raise RuntimeError("RoarSim policy image build failed")
    process = await asyncio.create_subprocess_exec(
        "docker", "run", "-i", "--rm", "--platform", "linux/amd64", image,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        if await asyncio.wait_for(process.stdout.readexactly(len(READY)), 30) != READY:
            raise RuntimeError("Invalid RoarSim policy startup response")
    except BaseException:
        process.stdin.close()
        raise
    return process


async def exchange(process, payload):
    async def tick():
        process.stdin.write(frame(payload))
        await process.stdin.drain()
        size = frame_size(await process.stdout.readexactly(HEADER.size))
        return decode_action(await process.stdout.readexactly(size))

    try:
        return await asyncio.wait_for(tick(), 3)
    except BaseException:
        process.stdin.close()
        raise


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
        self.shadow = await start_shadow()

    async def step(self):
        state = [*self.location.get_last_gym_observation(), *self.velocity.get_last_gym_observation(),
                 *self.rpy.get_last_gym_observation(), *self.vehicle._wrapped.get_angular_velocity()]
        hit = any(self.collision.get_last_observation().impulse_normal)
        action = await exchange(self.shadow, encode_state(state, hit))
        if action is not None:
            await self.vehicle.apply_action(action)
