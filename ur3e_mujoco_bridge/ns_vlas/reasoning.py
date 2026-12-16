"""Small deterministic symbolic planner; designed for future constraint rules."""

from .models import SceneObject, SceneRepresentation, TaskPlan, TaskType


class PlanningError(ValueError):
    pass


def _select_object(instruction: str, scene: SceneRepresentation) -> SceneObject:
    lowered = instruction.lower()
    candidates = list(scene.objects)
    for color in ("blue", "red", "green", "yellow"):
        if color in lowered:
            candidates = [item for item in candidates if item.color == color]
    if "cube" in lowered:
        candidates = [item for item in candidates if item.object_type == "cube"]
    if not candidates:
        raise PlanningError("No scene object satisfies the instruction")
    return candidates[0]


def plan_instruction(instruction: str, scene: SceneRepresentation) -> TaskPlan:
    """Map language + structured scene into a constrained high-level task."""
    lowered = instruction.strip().lower()
    if not lowered:
        raise PlanningError("Instruction is empty")
    selected = _select_object(lowered, scene)
    if "place" in lowered or "put" in lowered or "target" in lowered:
        if not scene.targets:
            raise PlanningError("A placement target was requested but none was perceived")
        target = scene.targets[0]
        return TaskPlan(TaskType.PICK_AND_PLACE, selected.id, target.id, instruction)
    if "pick" in lowered or "grasp" in lowered:
        return TaskPlan(TaskType.PICK, selected.id, None, instruction)
    raise PlanningError("Supported symbolic actions are pick/grasp and pick-and-place")
