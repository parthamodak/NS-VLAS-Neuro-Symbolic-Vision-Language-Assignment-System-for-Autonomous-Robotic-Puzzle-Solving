"""Perception → symbolic plan → high-level action orchestration."""

from dataclasses import dataclass

import numpy as np

from .actions import RobotAction, actions_for_plan
from .models import SceneRepresentation, TaskPlan
from .perception import ScenePerception
from .reasoning import plan_instruction


@dataclass(frozen=True)
class OrchestrationOutput:
    scene: SceneRepresentation
    plan: TaskPlan
    actions: tuple[RobotAction, ...]


class NSVLASOrchestrator:
    def __init__(self, perception: ScenePerception) -> None:
        self.perception = perception

    def process(self, image: np.ndarray, instruction: str) -> OrchestrationOutput:
        scene = self.perception.analyze(image)
        plan = plan_instruction(instruction, scene)
        return OrchestrationOutput(scene, plan, actions_for_plan(plan))
