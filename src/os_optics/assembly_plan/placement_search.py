"""Enumerate authorized board choices lazily, skipping only proven infeasible prefixes."""

from collections import defaultdict
from math import prod

from .component_trials import encode


def _interleave(choices):
    """Keep the user's first preference, then try other hardware before more holes on the same kit."""
    if len(choices) < 2:
        return choices
    families = defaultdict(list)
    for choice in choices:
        receiver = choice.get("receiver")
        if isinstance(receiver, dict):
            receiver = (receiver.get("kind"), receiver.get("sku"))
        key = encode([choice["recipe"], choice.get("support"), receiver])
        families[key].append(choice)
    # Stable sort by position within a family. Sparse families do not pad the other queues.
    ranked = [pair for family in families.values() for pair in enumerate(family)]
    return [choice for _, choice in sorted(ranked, key=lambda pair: pair[0])]


class PlacementSearch:
    """One group order. A variable prefix occupies a contiguous block in product order.

    First visit a diagonal through the product so that each group sees each choice early.
    Then scan the remaining blocks, jumping directly over failed prefixes. Only the first
    pass needs a record of visited blocks. No list of whole-board configurations is built.
    """

    def __init__(self, options):
        self.options = [_interleave(group) for group in options]
        self.sizes = tuple(map(len, self.options))
        self.total = prod(self.sizes)
        self.strides = []
        stride = self.total
        for size in self.sizes:
            stride //= size
            self.strides.append(stride)
        self.skipped = 0

    def reject(self, index):
        # The failed group was never exposed to any choice after index. This rejection
        # therefore applies to every possible suffix, even if its budget would be large.
        self.span = self.strides[index]
        self.skipped += self.span - 1

    def _trial(self, indices):
        self.span = 1
        return tuple(group[i] for group, i in zip(self.options, indices, strict=True))

    def __iter__(self):
        visited = {}
        spans = set()
        covered = 0
        for offset in range(max(self.sizes, default=1)):
            indices = tuple(offset % size for size in self.sizes)
            rank = sum(i * stride for i, stride in zip(indices, self.strides, strict=True))
            if any(visited.get(rank - rank % span) == span for span in spans):
                continue
            yield self._trial(indices)
            visited[rank - rank % self.span] = self.span
            spans.add(self.span)
            covered += self.span
            if covered == self.total:
                return

        rank = 0
        while rank < self.total:
            if rank in visited:
                rank += visited[rank]
                continue
            yield self._trial((rank // s) % n for s, n in zip(self.strides, self.sizes, strict=True))
            rank += self.span


def progress(allowed, attempts, skipped, *, optimal=False):
    untested = allowed - attempts - skipped
    stop = "OPTIMAL" if optimal else "ATTEMPT_LIMIT" if untested else "EXHAUSTIVE"
    return dict(allowed=allowed, attempts=attempts, skipped=skipped, untested=untested,
                budget_exhausted=stop == "ATTEMPT_LIMIT", stop_reason=stop)
