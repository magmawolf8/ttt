"""Interactive viewer: Panda with the hybrid end effector, holding its reset pose with the tool open.

Physics only, no policy. Close the window to stop. On macOS run with mjpython.
"""
import argparse
import time

import mujoco.viewer

from hybrid_env import PandaHybridEnv

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=44, help="card placement seed")
    args = parser.parse_args()
    env = PandaHybridEnv(args.seed)
    env.reset()
    try:
        with mujoco.viewer.launch_passive(env.sim.model._model, env.sim.data._data) as viewer:
            viewer.cam.lookat[:] = [.35, 0, .25]
            viewer.cam.distance = 1.5
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -30
            # Show visual meshes only, as the policy cameras do. Collision geoms (group 0) sit on
            # the same surfaces and z-fight with them; press 0 in the viewer to toggle them back.
            viewer.opt.geomgroup[0] = 0
            while viewer.is_running():
                start = time.monotonic()
                env.step([0.] * 6 + [-1.])  # one 20 Hz control step; zero motion, tool open
                viewer.sync()
                time.sleep(max(0, env.control_timestep - (time.monotonic() - start)))
    finally:
        env.close()
