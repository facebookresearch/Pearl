# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the root directory
# of this source tree.
#

import unittest

import gymnasium as gym
import torch
from pearl.utils.instantiations.environments.gym_environment import GymEnvironment


class OldGymEnvironment:
    action_space = gym.spaces.Discrete(2)
    observation_space = gym.spaces.Box(low=0, high=1, shape=(1,), dtype=float)
    spec = None

    def step(self, action: int) -> tuple[list[float], float, bool, dict[str, object]]:
        return [0.5], 1.0, True, {}

    def reset(self) -> tuple[list[float], dict[str, object]]:
        return [0.0], {}

    def render(self) -> None:
        pass

    def close(self) -> None:
        pass


class TestGymEnvironment(unittest.TestCase):
    def test_old_api_terminal_step_without_time_limit_info(self) -> None:
        environment = GymEnvironment(OldGymEnvironment())

        result = environment.step(torch.tensor([1]))

        self.assertTrue(result.terminated)
        self.assertFalse(result.truncated)
