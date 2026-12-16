"""Robot-independent high-level action sequence generation."""

from dataclasses import asdict, dataclass
from enum import Enum

from .models import TaskPlan, TaskType


class RobotActionType(str, Enum):
    MOVE_ABOVE_OBJECT = "MOVE_ABOVE_OBJECT"
    OPEN_GRIPPER = "OPEN_GRIPPER"
    DESCEND = "DESCEND"
    CLOSE_GRIPPER = "CLOSE_GRIPPER"
    LIFT = "LIFT"
    MOVE_TO_TARGET = "MOVE_TO_TARGET"
    RETREAT = "RETREAT"


@dataclass(frozen=True)
class RobotAction:
    action_type: RobotActionType
    object_id: str | None = None
    target_id: str | None = None

    def as_dict(self) -> dict:
        result = asdict(self)
        result["action_type"] = self.action_type.value
        return result


def actions_for_plan(plan: TaskPlan) -> tuple[RobotAction, ...]:
    sequence = [
        RobotAction(RobotActionType.MOVE_ABOVE_OBJECT, plan.object_id),
        RobotAction(RobotActionType.OPEN_GRIPPER, plan.object_id),
        RobotAction(RobotActionType.DESCEND, plan.object_id),
        RobotAction(RobotActionType.CLOSE_GRIPPER, plan.object_id),
        RobotAction(RobotActionType.LIFT, plan.object_id),
    ]
    if plan.task_type is TaskType.PICK_AND_PLACE:
        sequence.extend([
            RobotAction(RobotActionType.MOVE_TO_TARGET, plan.object_id, plan.target_id),
            RobotAction(RobotActionType.DESCEND, plan.object_id, plan.target_id),
            RobotAction(RobotActionType.OPEN_GRIPPER, plan.object_id, plan.target_id),
            RobotAction(RobotActionType.RETREAT, plan.object_id, plan.target_id),
        ])
    return tuple(sequence)
