"""Interactive MuJoCo scene viewer (close its window to stop). On macOS run with mjpython.

Default: the original UR7e + suction cup scene. --hybrid: Panda with the hybrid
jaw + vacuum end effector, holding its reset pose with the tool open. --kr6: the
KUKA KR 6 R900-2 with the hybrid tool, holding its reset pose via RSI streaming.
"""
import argparse
import time
import mujoco.viewer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--kr6", action="store_true")
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args()
    if args.kr6:
        from kr6_card_sim import KR6CardSim
        sim = KR6CardSim(args.seed)
        model, data, close = sim.model, sim.data, sim.close
        step = lambda: sim.step_physics(5)
    elif args.hybrid:
        from panda_suction import PandaHybridEnv
        env = PandaHybridEnv(args.seed)
        env.reset()
        model, data, close = env.sim.model._model, env.sim.data._data, env.close
        step = lambda: env.step([0.] * 6 + [-1.])  # 20 Hz control step, holds pose
    else:
        from card_sim import CardSim
        sim = CardSim()
        model, data, close = sim.model, sim.data, sim.close
        step = lambda: sim.step_physics(5)
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:]=[.35,0,.25]
            viewer.cam.distance=1.5
            viewer.cam.azimuth=135
            viewer.cam.elevation=-30
            while viewer.is_running():
                start=time.monotonic()
                step()
                viewer.sync()
                time.sleep(max(0,.01-(time.monotonic()-start)))
    finally:
        close()
