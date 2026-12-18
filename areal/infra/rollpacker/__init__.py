# SPDX-License-Identifier: Apache-2.0
"""RollPacker: speculative batch scheduling plugin for AReaL.

Two orthogonal speculation layers:

* Round level (:class:`PackedRoundScheduler`): each rollout round admits
  ``batch_size + extra_prompts`` prompts, keeps the first ``batch_size``
  completed groups and defers the surplus prompts to the next round.
* Prompt level (:class:`PackedGroupRunner`): ``PackedRLVRWorkflow`` and
  ``PackedAgenticWorkflow`` race ``group_size + extra_samples`` candidates
  and keep the first ``group_size`` valid trajectories.

Losers are cancelled through the bounded :class:`SessionFence`.
"""

from areal.infra.rollpacker.config import RollPackerConfig
from areal.infra.rollpacker.race import (
    PackedGroupRunner,
    PackedRaceResult,
    SessionFence,
)
from areal.infra.rollpacker.runner import (
    PackedRoundResult,
    PackedRoundScheduler,
    sample_packed_round,
)
from areal.infra.rollpacker.stream import (
    PromptStream,
    ResumablePromptStream,
    StatefulPromptSource,
)

__all__ = [
    "PackedGroupRunner",
    "PackedRaceResult",
    "PackedRoundResult",
    "PackedRoundScheduler",
    "PromptStream",
    "ResumablePromptStream",
    "RollPackerConfig",
    "SessionFence",
    "StatefulPromptSource",
    "sample_packed_round",
]