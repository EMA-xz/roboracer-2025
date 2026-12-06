# MIT License
import time
import unittest

import numpy as np
from f1tenth_gym.envs import F110Env
from f1tenth_gym.envs.collision_models import get_vertices, collision
from f1tenth_gym.envs.env_config import EnvConfig, LoopCounterMode, ResetConfig, SimulationConfig
from f1tenth_gym.envs.reset import ResetStrategy
from f1tenth_gym.envs.track import Track, TrackSpec


# Copyright (c) 2020 Joseph Auckley, Matthew O'Kelly, Aman Sinha, Hongrui Zheng

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


class CollisionTests(unittest.TestCase):
    def setUp(self):
        # test params
        np.random.seed(1234)

        # Collision check body
        self.vertices1 = np.asarray([[4, 11.0], [5, 5], [9, 9], [10, 10]])

        # car size
        self.length = 0.32
        self.width = 0.22

    def test_wall_collision_keeps_heading_and_reports_zero_speed(self):
        occupancy = np.full((400, 300), 255, dtype=np.uint8)
        occupancy[:, 200:] = 0
        track_spec = TrackSpec('wall', None, 0.02, (0., 0., 0.), 0, 0.65, 0.196)
        env = F110Env(EnvConfig(
            map_name=Track(track_spec, occupancy),
            simulation_config=SimulationConfig(
                loop_counter=LoopCounterMode.TOGGLE, compute_frenet_frame=False,
            ),
            reset_config=ResetConfig(strategy=ResetStrategy.MAP_RANDOM_STATIC),
            render_enabled=False,
        ))
        self.addCleanup(env.close)
        heading = np.pi / 6
        env.reset(options={'poses': np.array([[2., 4., heading]])})

        for _ in range(500):
            prior_pose = env.sim.state.poses[0].copy()
            _, _, collided, _, _ = env.step(np.array([[0., 1.5]]))
            if collided:
                break
        else:
            self.fail('The car did not reach the wall.')

        stopped = env.sim.state.standard_state[0]
        self.assertAlmostEqual(stopped[4], heading)
        np.testing.assert_array_equal(stopped[[3, 5, 6]], 0.)
        np.testing.assert_array_equal(env.sim.state.poses[0], prior_pose)

        _, _, collided, _, _ = env.step(np.array([[0., 0.]]))
        self.assertFalse(collided)
        np.testing.assert_array_equal(env.sim.state.poses[0], prior_pose)

    def test_get_vert(self, debug=False):
        test_pose = np.array([2.3, 6.7, 0.8])
        vertices = get_vertices(test_pose, self.length, self.width)
        rect = np.vstack((vertices, vertices[0, :]))
        if debug:
            import matplotlib.pyplot as plt

            plt.scatter(test_pose[0], test_pose[1], c="red")
            plt.plot(rect[:, 0], rect[:, 1])
            plt.xlim([1, 4])
            plt.ylim([5, 8])
            plt.axes().set_aspect("equal")
            plt.show()
        self.assertTrue(vertices.shape == (4, 2))

    def test_get_vert_fps(self):
        test_pose = np.array([2.3, 6.7, 0.8])
        start = time.time()
        for _ in range(1000):
            get_vertices(test_pose, self.length, self.width)
        elapsed = time.time() - start
        fps = 1000 / elapsed
        print("get vertices fps:", fps)
        self.assertGreater(fps, 500)

    def test_random_collision(self):
        # perturb the body by a small amount and make sure it all collides with the original body
        for _ in range(1000):
            a = self.vertices1 + np.random.normal(size=(self.vertices1.shape)) / 100.0
            b = self.vertices1 + np.random.normal(size=(self.vertices1.shape)) / 100.0
            self.assertTrue(collision(a, b))

    def test_fps(self):
        # also perturb the body but mainly want to test GJK speed
        start = time.time()
        for _ in range(1000):
            a = self.vertices1 + np.random.normal(size=(self.vertices1.shape)) / 100.0
            b = self.vertices1 + np.random.normal(size=(self.vertices1.shape)) / 100.0
            collision(a, b)
        elapsed = time.time() - start
        fps = 1000 / elapsed
        print("gjk fps:", fps)
        # self.assertGreater(fps, 500)  This is a platform dependent test, not ideal.
