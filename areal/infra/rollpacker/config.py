# SPDX-License-Identifier: Apache-2.0
"""Configuration for the RollPacker batch scheduler."""

from dataclasses import dataclass


@dataclass
class RollPackerConfig:
    """RollPacker: short-round speculation with deferred long-prompt scheduling.

    When ``enable`` is True, ``PPOTrainer`` prepares each rollout batch with
    ``prepare_packed_batch``: every round admits ``batch_size + extra_prompts``
    prompts concurrently, accepts the first ``batch_size`` completed groups
    and returns the surplus prompts to the front of the prompt stream for the
    next round. Inside one prompt, the packed workflows
    (``PackedRLVRWorkflow`` / ``PackedAgenticWorkflow``) race
    ``group_size + extra_samples`` candidates and keep the first
    ``group_size`` valid trajectories.

    ``extra_prompts == 0`` and ``extra_samples == 0`` reduce to the standard
    round-robin batch behaviour.
    """

    enable: bool = False
    extra_prompts: int = 0
    extra_samples: int = 0

    def __post_init__(self) -> None:
        self.enable = bool(self.enable)
        self.extra_prompts = int(self.extra_prompts)
        self.extra_samples = int(self.extra_samples)
        if self.extra_prompts < 0:
            raise ValueError(
                f"rollpacker.extra_prompts must be >= 0, got {self.extra_prompts}"
            )
        if self.extra_samples < 0:
            raise ValueError(
                f"rollpacker.extra_samples must be >= 0, got {self.extra_samples}"
            )