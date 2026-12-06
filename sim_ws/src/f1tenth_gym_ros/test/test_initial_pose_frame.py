"""Exercise the actual callback with mocked simulator boundaries; no ROS needed."""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
from scipy.spatial.transform import Rotation

source = Path(__file__).resolve().parents[1] / 'f1tenth_gym_ros' / 'gym_bridge.py'
tree = ast.parse(source.read_text())
method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'ego_reset_callback')
space = {'np': np, 'PoseStamped': NS, 'Rotation': Rotation}
exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), space)
callback = space['ego_reset_callback']

class ResetTests(unittest.TestCase):
    def setUp(self):
        self.node = NS(sim_paused=False, ego_pose=[9., 8., 0.], env=Mock(),
                       _frames=NS(transform_pose=Mock(return_value=None)),
                       _update_sim_state=Mock())
        self.node._all_poses = lambda: [self.node.ego_pose]

    def message(self, frame):
        q = Rotation.from_euler('z', 0.6).as_quat()
        return NS(header=NS(frame_id=frame), pose=NS(pose=NS(
            position=NS(x=1.2, y=-3.4), orientation=NS(x=q[0], y=q[1], z=q[2], w=q[3]))))

    def test_map_resets_to_requested_position_and_yaw(self):
        message = self.message('map')
        map_pose = NS(header=message.header, pose=message.pose.pose)
        self.node._frames.transform_pose.return_value = map_pose
        callback(self.node, message)
        self.node._frames.transform_pose.assert_called_once_with(map_pose, 'map')
        np.testing.assert_allclose(self.node.ego_pose, [1.2, -3.4, .6])
        self.node.env.reset.assert_called_once()
        np.testing.assert_allclose(self.node.env.reset.call_args.kwargs['options']['poses'], [[1.2, -3.4, .6]])
        self.node._update_sim_state.assert_called_once()

    def test_cross_frame_reset_uses_transformed_coordinates(self):
        message = self.message('odom')
        map_message = self.message('map')
        map_pose = NS(header=map_message.header, pose=map_message.pose.pose)
        map_pose.pose.position.x, map_pose.pose.position.y = 11., 22.
        self.node._frames.transform_pose.return_value = map_pose
        callback(self.node, message)
        self.node._frames.transform_pose.assert_called_once_with(
            NS(header=message.header, pose=message.pose.pose), 'map'
        )
        np.testing.assert_allclose(self.node.ego_pose, [11., 22., .6])
        np.testing.assert_allclose(
            self.node.env.reset.call_args.kwargs['options']['poses'], [[11., 22., .6]]
        )
        self.node._update_sim_state.assert_called_once()

    def test_unavailable_transform_does_not_reset_simulator(self):
        callback(self.node, self.message('odom'))
        self.assertEqual(self.node.ego_pose, [9., 8., 0.])
        self.node.env.reset.assert_not_called()
        self.node._update_sim_state.assert_not_called()

    def test_paused_behavior_is_preserved(self):
        self.node.sim_paused = True
        callback(self.node, self.message('map'))
        self.node._frames.transform_pose.assert_not_called()
        self.node.env.reset.assert_not_called()
        self.assertEqual(self.node.ego_pose, [9., 8., 0.])

if __name__ == '__main__':
    unittest.main()
