# Structured NS-VLAS pipeline

`MujocoRGBCamera` renders `vla_camera` → `ScenePerception.analyze(image)` →
`SceneRepresentation` → `plan_instruction` → `TaskPlan` → `RobotAction`
sequence → `/ns_vlas/*` ROS JSON topics → existing `PickTaskController` → DLS
IK → MuJoCo contact/friction verification.

The initial `mock_mujoco` backend is test-only and reads the existing cube's
simulator pose after requiring an RGB image. It is not a VLM and does not claim
visual detection. Its interface can be replaced by a real image-only VLM
without changing the planner or executor.

The current scene contains a blue cube but no semantic placement target. The
planner accepts placement language but rejects it with a structured failure
until target perception and a placement executor are added.
