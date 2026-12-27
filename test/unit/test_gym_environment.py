# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#


import unittest

import gymnasium as gym
import numpy as np
from pearl.utils.instantiations.environments.gym_environment import GymEnvironment


class NewAPIEnv(gym.Env):
    def __init__(self) -> None:
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float64
        )
        self.reset_calls = 0
        self.last_seed: int | None = None

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        del options
        self.reset_calls += 1
        self.last_seed = seed
        return np.array([self.reset_calls, 0.0], dtype=np.float64), {}


class LegacyAPIEnv:
    def __init__(self) -> None:
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float64
        )
        self.reset_calls = 0

    def reset(self) -> np.ndarray:
        self.reset_calls += 1
        return np.array([self.reset_calls, 0.0], dtype=np.float64)


class TestGymEnvironmentReset(unittest.TestCase):
    def test_new_api_resets_once_and_forwards_seed(self) -> None:
        env = NewAPIEnv()

        observation, _ = GymEnvironment(env).reset(seed=123)

        self.assertEqual(env.reset_calls, 1)
        self.assertEqual(env.last_seed, 123)
        self.assertEqual(observation.dtype, np.float32)
        np.testing.assert_array_equal(observation, np.array([1.0, 0.0], dtype=np.float32))

    def test_legacy_api_accepts_direct_observation(self) -> None:
        env = LegacyAPIEnv()

        observation, _ = GymEnvironment(env).reset(seed=123)

        self.assertEqual(env.reset_calls, 1)
        self.assertEqual(observation.dtype, np.float32)
        np.testing.assert_array_equal(observation, np.array([1.0, 0.0], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
