"""Serializable typed contracts shared by perception, reasoning, and ROS."""

from dataclasses import asdict, dataclass, field
from enum import Enum


@dataclass(frozen=True)
class SceneObject:
    id: str
    object_type: str
    color: str
    position: tuple[float, float, float]
    confidence: float
    role: str = "object"


@dataclass(frozen=True)
class SceneRepresentation:
    objects: tuple[SceneObject, ...] = ()
    targets: tuple[SceneObject, ...] = ()
    perception_backend: str = "unknown"

    def as_dict(self) -> dict:
        return asdict(self)


class TaskType(str, Enum):
    PICK = "pick"
    PICK_AND_PLACE = "pick_and_place"


@dataclass(frozen=True)
class TaskPlan:
    task_type: TaskType
    object_id: str
    target_id: str | None
    instruction: str

    def as_dict(self) -> dict:
        result = asdict(self)
        result["task_type"] = self.task_type.value
        return result


@dataclass(frozen=True)
class ExecutionResult:
    success: bool
    failure_reason: str | None = None
    details: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)
