# SPDX-License-Identifier: Apache-2.0
"""Prompt stream: ordered, replayable prompt supply for packed rollout rounds."""

from collections import deque
from collections.abc import Iterable, Iterator
from typing import Any

_END = object()


def _flatten_batch(item: Any) -> list[dict[str, Any]]:
    """Normalize a dataloader batch into a list of prompt dicts."""
    if isinstance(item, dict):
        return [item]
    if isinstance(item, (list, tuple)):
        out: list[dict[str, Any]] = []
        for sub in item:
            out.extend(_flatten_batch(sub))
        return out
    raise TypeError(f"Unsupported prompt batch item type: {type(item).__name__}")


class StatefulPromptSource:
    """Adapt a dataloader or prompt iterable into a flat prompt iterator.

    * ``StatefulDataLoader`` (torchdata) yields batches (lists of dicts) and
      supports ``state_dict`` / ``load_state_dict``; those are forwarded so
      resumption reuses the dataloader's own cursor.
    * A plain iterable of prompt dicts is also accepted.
    """

    def __init__(self, loader: Iterable[Any]):
        if loader is None:
            raise ValueError("StatefulPromptSource requires a dataloader or iterable")
        self.loader = loader
        self.epoch = 0

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for batch in self.loader:
            yield from _flatten_batch(batch)

    def state_dict(self) -> Any:
        fn = getattr(self.loader, "state_dict", None)
        return fn() if callable(fn) else None

    def load_state_dict(self, state: Any) -> None:
        fn = getattr(self.loader, "load_state_dict", None)
        if state is not None and callable(fn):
            fn(state)


class PromptStream:
    """Ordered prompt supply with deferred re-entry.

    ``take(n)`` hands out the next ``n`` prompts (deferred prompts first, then
    fresh prompts from ``source``). ``return_to_front(prompts)`` re-inserts
    unconsumed prompts *in their original order* at the head of the stream so
    they take the earliest slots of the next round. With ``cycle=True`` the
    source restarts after exhaustion (training is multi-epoch).
    """

    def __init__(self, source: Iterable[dict[str, Any]], *, cycle: bool = True):
        self._source = source
        self._cycle = bool(cycle)
        self._iter: Iterator[dict[str, Any]] | None = None
        self._deferred: deque[dict[str, Any]] = deque()
        self._issued = 0
        self._epochs = 0
        self._exhausted = False

    @property
    def issued(self) -> int:
        return self._issued

    @property
    def deferred_count(self) -> int:
        return len(self._deferred)

    @property
    def epochs(self) -> int:
        return self._epochs

    def _next_fresh(self) -> Any:
        if self._exhausted:
            return _END
        while True:
            if self._iter is None:
                self._iter = iter(self._source)
            try:
                return next(self._iter)
            except StopIteration:
                self._iter = None
                self._epochs += 1
                if not self._cycle:
                    self._exhausted = True
                    return _END

    def take(self, n: int) -> list[dict[str, Any]]:
        if n < 0:
            raise ValueError(f"take(n) requires n >= 0, got {n}")
        out: list[dict[str, Any]] = []
        while len(out) < n:
            if self._deferred:
                out.append(self._deferred.popleft())
                continue
            item = self._next_fresh()
            if item is _END:
                break
            out.append(item)
        self._issued += len(out)
        return out

    def return_to_front(self, prompts: list[dict[str, Any]]) -> None:
        for prompt in reversed(prompts):
            self._deferred.appendleft(prompt)

    def has_more(self) -> bool:
        return bool(self._deferred) or not self._exhausted or self._cycle


class ResumablePromptStream(PromptStream):
    """PromptStream with ``state_dict`` / ``load_state_dict``.

    Deferred prompts are serialized as-is, so they must be picklable (plain
    dict/list/str prompts are).
    """

    def state_dict(self) -> dict[str, Any]:
        fn = getattr(self._source, "state_dict", None)
        return {
            "deferred": list(self._deferred),
            "source": fn() if callable(fn) else None,
            "issued": self._issued,
            "epochs": self._epochs,
            "exhausted": self._exhausted,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._deferred = deque(state.get("deferred", []))
        self._iter = None
        self._issued = int(state.get("issued", 0))
        self._epochs = int(state.get("epochs", 0))
        self._exhausted = bool(state.get("exhausted", False))
        fn = getattr(self._source, "load_state_dict", None)
        if callable(fn):
            fn(state.get("source"))