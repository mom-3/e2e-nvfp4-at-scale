"""Version indexing shared by rollout and durable checkpoints."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Lag:
    updates: int

    def __post_init__(self):
        if self.updates not in (0, 4, 16):
            raise ValueError("Allowed lag values are 0, 4, and 16")

    def actor(self, learner):
        if learner < 0:
            raise ValueError("Negative learner version")
        return max(0, learner - self.updates)

    def live(self, learner):
        return range(self.actor(learner), learner + 1)
