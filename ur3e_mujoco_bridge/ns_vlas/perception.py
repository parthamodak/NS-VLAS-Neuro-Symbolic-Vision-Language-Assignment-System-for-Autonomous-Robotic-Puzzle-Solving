"""Replaceable scene-perception interfaces.

MockMujocoPerception is explicitly development-only: it uses simulator state
after receiving an RGB image, and is never presented as visual VLM inference.
"""

from abc import ABC, abstractmethod

import mujoco
import numpy as np

from .models import SceneObject, SceneRepresentation


class ScenePerception(ABC):
    @abstractmethod
    def analyze(self, image: np.ndarray) -> SceneRepresentation:
        """Return typed scene semantics from an RGB image."""


class MockMujocoPerception(ScenePerception):
    """TEST-ONLY ground-truth adapter for the existing MuJoCo cube scene."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        if self.cube_body_id < 0:
            raise ValueError("Mock perception requires body 'cube'")

    def analyze(self, image: np.ndarray) -> SceneRepresentation:
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Perception requires an RGB image, even in mock mode")
        position = tuple(float(value) for value in self.data.xpos[self.cube_body_id])
        cube = SceneObject("cube_1", "cube", "blue", position, 1.0)
        return SceneRepresentation(objects=(cube,), perception_backend="mock_mujoco_ground_truth")
