from __future__ import annotations

import unittest
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sim2real_dr.episode_feedback import EpisodeFeedbackWrapper


class _FeedbackEnv(gym.Env):
    observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, *, truncated: bool = False):
        super().__init__()
        self.sample_id = 0
        self.feedback = []
        self._truncated = truncated

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sample_id += 1
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        return (
            np.zeros(1, dtype=np.float32),
            1.5,
            not self._truncated,
            self._truncated,
            {},
        )

    def on_episode_end(self, episode_return, episode_len, truncated=False):
        self.feedback.append(
            (self.sample_id, episode_return, episode_len, truncated)
        )


class EpisodeFeedbackWrapperTest(unittest.TestCase):
    def test_feedback_precedes_next_reset(self):
        base = _FeedbackEnv()
        env = EpisodeFeedbackWrapper(base)

        env.reset(seed=7)
        env.step(0)
        env.reset()

        self.assertEqual(base.sample_id, 2)
        self.assertEqual(base.feedback, [(1, 1.5, 1, False)])

    def test_truncation_is_forwarded(self):
        base = _FeedbackEnv(truncated=True)
        env = EpisodeFeedbackWrapper(base)

        env.reset(seed=7)
        env.step(0)

        self.assertEqual(base.feedback, [(1, 1.5, 1, True)])


if __name__ == "__main__":
    unittest.main()
