"""Run OpenPI's own scripts with the board configurations registered.

  python cli.py train <config> --exp-name NAME [OpenPI train flags]
  python cli.py norm-stats --config-name <config>
  python cli.py serve [--port N] policy:checkpoint --policy.config <config> --policy.dir DIR
  python cli.py describe <config>      # parameter counts: trainable and frozen

OPENPI_DIR must point at the OpenPI checkout whose environment runs this.
"""
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ttt_openpi  # noqa: E402

SCRIPTS = {"train": "scripts/train.py", "norm-stats": "scripts/compute_norm_stats.py", "serve": "scripts/serve_policy.py"}


def describe(name):
    import json

    import flax.nnx as nnx
    import jax
    import numpy as np
    import openpi.training.config as _config

    config = _config.get_config(name)
    params = nnx.state(config.model.create(jax.random.key(0)))

    def leaves(state):
        flat, _ = jax.tree_util.tree_flatten_with_path(state.to_pure_dict())
        return [([str(getattr(key, "key", key)) for key in path], int(np.prod(value.shape))) for path, value in flat]

    total = sum(size for _, size in leaves(params))
    groups = {}
    for path, size in leaves(params.filter(config.trainable_filter)):
        key = "/".join(path[:2])
        groups[key] = groups.get(key, 0) + size
    trainable = sum(groups.values())
    print(json.dumps({"config": name, "total_parameters": total, "trainable_parameters": trainable,
                      "frozen_parameters": total - trainable, "trainable_by_module": groups}, indent=1))


def main():
    ttt_openpi.register()
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "describe":
        return describe(rest[0])
    openpi = Path(os.environ["OPENPI_DIR"])
    sys.argv = [str(openpi / SCRIPTS[command]), *rest]
    sys.path.insert(0, str(openpi))
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
