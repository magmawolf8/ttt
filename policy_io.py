"""The policy's observation, built in exactly one place for collection, replay and evaluation."""
import numpy as np
from robosuite.utils.transform_utils import quat2axisangle

IMAGE_KEYS = {"image": "agentview_image", "wrist_image": "gripper0_wrist_cam_image", "pad_image": "gripper0_pad_cam_image"}


def policy_observation(obs, prompt):
    """Three 224 px RGB views, an 8-value state and the instruction. No object pose, no seal flag.

    Images are rotated by 180 degrees, the same treatment OpenPI's LIBERO pipeline gives
    robosuite renders (which arrive vertically flipped), so the pretrained checkpoint sees the
    external and wrist views the way it was trained to. State is end-effector position,
    axis-angle orientation and the two jaw positions, as in LIBERO.
    """
    result = {f"observation/{name}": np.ascontiguousarray(obs[key][::-1, ::-1]) for name, key in IMAGE_KEYS.items()}
    result["observation/state"] = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),
                                                  obs["robot0_gripper_qpos"]]).astype(np.float32)
    result["prompt"] = prompt
    return result
