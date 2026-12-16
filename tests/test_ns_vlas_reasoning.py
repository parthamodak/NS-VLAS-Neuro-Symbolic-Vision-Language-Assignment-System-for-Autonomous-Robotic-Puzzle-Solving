import unittest

import numpy as np

from ur3e_mujoco_bridge.ns_vlas.actions import RobotActionType, actions_for_plan
from ur3e_mujoco_bridge.ns_vlas.models import SceneObject, SceneRepresentation, TaskType
from ur3e_mujoco_bridge.ns_vlas.perception import MockMujocoPerception
from ur3e_mujoco_bridge.ns_vlas.reasoning import PlanningError, plan_instruction


class TestNSVLASReasoning(unittest.TestCase):
    def setUp(self):
        self.scene = SceneRepresentation(
            objects=(SceneObject("cube_1", "cube", "blue", (0.1, 0.25, 0.025), 0.96),)
        )

    def test_blue_cube_pick_plan_and_actions(self):
        plan = plan_instruction("Pick up the blue cube.", self.scene)
        self.assertEqual(plan.task_type, TaskType.PICK)
        self.assertEqual(plan.object_id, "cube_1")
        actions = actions_for_plan(plan)
        self.assertEqual(actions[0].action_type, RobotActionType.MOVE_ABOVE_OBJECT)
        self.assertEqual(actions[-1].action_type, RobotActionType.LIFT)

    def test_target_request_requires_target(self):
        with self.assertRaises(PlanningError):
            plan_instruction("Put the blue cube in the blue target", self.scene)


if __name__ == "__main__":
    unittest.main()
