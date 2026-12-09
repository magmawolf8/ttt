"""OpenPI training configurations for the board tasks. Runs in OpenPI's own environment.

The policy interface follows OpenPI's LIBERO setup (7 action values, ten-step chunks, 8-value
state that pi0.5 ignores), with one change: the third image slot carries the pad camera.

  ttt_lora      LoRA on the PaliGemma language model and the action expert; the vision encoder
                and the projections train fully. OpenPI's documented low-memory route.
  ttt_expert    Language model frozen; action expert, vision encoder and projections train
                fully. No LoRA.
  ttt_debug     Tiny random model, for testing the pipeline on a CPU.

Environment variables: TTT_REPO_ID (LeRobot dataset id), TTT_STEPS (training steps, also the
cosine schedule length), TTT_BASE (starting checkpoint: a `params` directory, local or gs://),
TTT_PEAK_LR and TTT_WARMUP (learning-rate peak and warm-up steps, for continued training),
TTT_STATE_INPUT (1: give the model the arm state; must be the same for training and serving).
"""
import dataclasses
import os

import flax.nnx as nnx
import numpy as np
import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
from openpi.shared import nnx_utils
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

REPO_ID = os.environ.get("TTT_REPO_ID", "ttt/board")
STEPS = int(os.environ.get("TTT_STEPS", "8000"))
BASE = os.environ.get("TTT_BASE", "gs://openpi-assets/checkpoints/pi05_libero/params")
IMAGE_SLOTS = {"base_0_rgb": "observation/image", "left_wrist_0_rgb": "observation/wrist_image",
               "right_wrist_0_rgb": "observation/pad_image"}


def _image(image):
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    return image


@dataclasses.dataclass(frozen=True)
class BoardInputs(_transforms.DataTransformFn):
    """Dataset rows and live observations to model inputs. Used for training and inference."""

    def __call__(self, data: dict) -> dict:
        inputs = {"state": data["observation/state"],
                  "image": {slot: _image(data[key]) for slot, key in IMAGE_SLOTS.items()},
                  "image_mask": {slot: np.True_ for slot in IMAGE_SLOTS}}
        for key in ("actions", "prompt"):
            if key in data:
                inputs[key] = data[key]
        return inputs


@dataclasses.dataclass(frozen=True)
class BoardOutputs(_transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :7])}


@dataclasses.dataclass(frozen=True)
class BoardDataConfig(_config.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        repack = _transforms.Group(inputs=[_transforms.RepackTransform({
            "observation/image": "image", "observation/wrist_image": "wrist_image", "observation/pad_image": "pad_image",
            "observation/state": "state", "actions": "actions", "prompt": "prompt"})])
        # Actions are already OSC deltas, so no delta transform.
        data = _transforms.Group(inputs=[BoardInputs()], outputs=[BoardOutputs()])
        return dataclasses.replace(self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
                                   data_transforms=data, model_transforms=_config.ModelTransformFactory()(model_config))


def _data():
    return BoardDataConfig(repo_id=REPO_ID, base_config=_config.DataConfig(prompt_from_task=True))


PEAK_LR = float(os.environ.get("TTT_PEAK_LR", "5e-5"))
WARMUP = int(os.environ.get("TTT_WARMUP", str(min(1000, STEPS // 10))))


def _schedule():
    return _optimizer.CosineDecaySchedule(warmup_steps=WARMUP, peak_lr=PEAK_LR, decay_steps=STEPS, decay_lr=min(5e-6, PEAK_LR / 4))


# pi0.5 reads the arm state only as numbers written into the prompt (256 bins per value), and
# `pi05_libero`, which these configurations start from, was trained without it. Without the
# state the model has to judge where the tool is from the 224-pixel images alone.
STATE_INPUT = os.environ.get("TTT_STATE_INPUT", "0") == "1"

_LORA = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=STATE_INPUT,
                             paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
_FULL = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=STATE_INPUT)
# Freeze the PaliGemma language model ("llm" parameters without the action expert's "_1" suffix).
_FREEZE_LANGUAGE_MODEL = nnx.All(nnx_utils.PathRegex(".*llm.*"), nnx.Not(nnx_utils.PathRegex(".*llm.*_1.*")))

CONFIGS = [
    _config.TrainConfig(
        name="ttt_lora", model=_LORA, data=_data(), freeze_filter=_LORA.get_freeze_filter(), ema_decay=None,
        weight_loader=weight_loaders.CheckpointWeightLoader(BASE), lr_schedule=_schedule(),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0), batch_size=32, num_train_steps=STEPS,
        save_interval=1000, keep_period=1000, wandb_enabled=False),
    _config.TrainConfig(
        name="ttt_expert", model=_FULL, data=_data(), freeze_filter=_FREEZE_LANGUAGE_MODEL, ema_decay=None,
        weight_loader=weight_loaders.CheckpointWeightLoader(BASE), lr_schedule=_schedule(),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0), batch_size=32, num_train_steps=STEPS,
        save_interval=1000, keep_period=1000, wandb_enabled=False),
    _config.TrainConfig(
        name="ttt_debug",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False,
                                   paligemma_variant="dummy", action_expert_variant="dummy"),
        data=_data(), ema_decay=None, batch_size=2, num_train_steps=STEPS, save_interval=10, keep_period=10,
        num_workers=0, wandb_enabled=False),
]


def register():
    for config in CONFIGS:
        _config._CONFIGS_DICT[config.name] = config  # noqa: SLF001
