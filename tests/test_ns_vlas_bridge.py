import unittest

import mujoco
import rclpy
from std_msgs.msg import String

from ur3e_mujoco_bridge.mujoco_bridge import MujocoBridge
from ur3e_mujoco_bridge.task_controller import TaskState


class TestNSVLASBridge(unittest.TestCase):
    def test_mock_perception_to_existing_executor(self):
        rclpy.init(args=["--ros-args", "-p", "ns_vlas_enabled:=true"])
        node = MujocoBridge()
        try:
            node._command_callback(String(data="Pick up the blue cube."))
            self.assertIsNotNone(node.active_ns_vlas_plan)
            self.assertEqual(node.task.state, TaskState.APPROACH)
            for _ in range(70000):
                node.task.update()
                mujoco.mj_step(node.model, node.data)
                if node.task.state in {TaskState.SUCCESS, TaskState.FAILED}:
                    break
            self.assertEqual(node.task.state, TaskState.SUCCESS)
            self.assertIsNone(node.active_ns_vlas_plan)
        finally:
            if node.vla_camera is not None:
                node.vla_camera.close()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    unittest.main()
