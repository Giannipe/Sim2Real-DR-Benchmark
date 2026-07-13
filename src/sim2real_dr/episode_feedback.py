"""Episode-level feedback delivered before a vectorized environment resets.

Stable-Baselines3 vectorized environments automatically reset a completed
environment before invoking step callbacks. Adaptive domain-randomization
methods need the return to be associated with the parameters that produced it,
so the feedback hook must run inside the Gymnasium wrapper stack instead.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym


class EpisodeFeedbackWrapper(gym.Wrapper):
    """Call ``env.unwrapped.on_episode_end`` before returning a terminal step."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._episode_return = 0.0
        self._episode_length = 0
        self._feedback_sent = False

    def reset(self, **kwargs: Any):
        self._episode_return = 0.0
        self._episode_length = 0
        self._feedback_sent = False
        return self.env.reset(**kwargs)

    def step(self, action: Any):
        observation, reward, terminated, truncated, info = self.env.step(action)

        self._episode_return += float(reward)
        self._episode_length += 1

        if (terminated or truncated) and not self._feedback_sent:
            unwrapped = self.env.unwrapped
            handler = getattr(unwrapped, "on_episode_end", None)
            if callable(handler):
                handler(
                    episode_return=float(self._episode_return),
                    episode_len=int(self._episode_length),
                    truncated=bool(truncated),
                )
            self._feedback_sent = True

        return observation, reward, terminated, truncated, info
