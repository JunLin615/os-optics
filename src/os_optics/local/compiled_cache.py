"""Compiled elements kept across lowerings: ``CompiledElementCache``, the bounded store an ``EvaluationSession`` owns.

``lower_project(..., compiled=cache)`` takes each element it can from ``cache`` and adds the ones it compiles. An entry is
keyed by what its compilation reads (``lowering._declared_element``, ``lowering.lower_project``): a catalog product by the
product, the catalog object and release it is published in and the model kind; a declared model -- a component's, or one
member (one array cell) of a ``COMPOUND`` unit -- by a digest of its own model and of the materials, coatings and member
models it names, with its instance and member id; both with the design-point tolerances and the propagation environment.
A pose is never part of a key: an element is placed after it is taken (``lowering._positioned``).

The store holds at most ``bound`` entries between lowerings, least recently used first out: a lowering may hold more
while it runs (it never evicts what it is using), and trims to the bound when it ends. ``max_entries=None`` (automatic):
the bound is twice the most entries one lowering used, and at least ``AUTOMATIC_MINIMUM``; ``0`` keeps nothing (every
lowering compiles every element). ``counts()``: what was compiled and reused (components and compound members apart),
evicted and held. One lowering at a time: the store is not thread-safe.

The optical-solid check of a lowering made with the store (``lowering.solid_check``) keeps each placed body with its own
findings here too (``inspected``), by a digest of exactly what that body and those findings are computed from
(``optical_solids.body_key``: the element's model, surfaces and solid, its instance and member, never its pose), within
the same bound, least recently used first out: an unchanged lens element is not inspected again. The checks between
bodies and against unit envelopes depend on the poses and always run.

A plain dictionary given as ``compiled=`` keeps the rule it always had (``_LatestLowering``): it holds the entries of the
latest lowering made with it, and an entry the lowering did not use is dropped.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from typing import Any

#: The automatic bound: twice the most entries one lowering used (``AUTOMATIC_FACTOR``), and at least this many.
AUTOMATIC_FACTOR = 2
AUTOMATIC_MINIMUM = 32

#: The counters of ``CompiledElementCache.counts`` (also in ``EvaluationSession.statistics``).
COUNT_NAMES = ("compiled_elements", "reused_elements", "compiled_members", "reused_members", "evicted_elements",
               "held_elements", "compiled_cache_size", "inspected_bodies", "reused_bodies", "evicted_bodies", "held_bodies")


class Held:
    """An object a cache key names by its identity and keeps alive (the catalog a product compiled from): equal only to a
    ``Held`` of the same object, so a key whose object is gone can never be met by another object at the same address."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Held) and other.value is self.value

    def __hash__(self) -> int:
        return id(self.value)

    def __repr__(self) -> str:
        return f"Held({type(self.value).__name__} at {id(self.value):#x})"


#: ``compile_()`` of ``element``: the compiled element and whether it may be kept (its compilation read nothing its key
#: does not name).
Compile = Callable[[], tuple[Any, bool]]


class CompiledElementCache(Mapping[tuple, Any]):
    """Compiled elements kept across lowerings (module docstring), least recently used first out.

    ``max_entries``: ``None`` -- automatic (``max(AUTOMATIC_FACTOR`` x the most entries one lowering used,
    ``AUTOMATIC_MINIMUM)``); an ``int >= 0`` -- that many (``0`` keeps nothing). ``ValueError`` for anything else. As a
    read-only ``Mapping`` it is the entries it holds now (key -> compiled element, least recently used first)."""

    def __init__(self, max_entries: int | None = None) -> None:
        if max_entries is not None and (isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 0):
            raise ValueError(f"compiled_cache_size is None (automatic) or a whole number >= 0, not {max_entries!r}")
        self.max_entries = max_entries
        self._entries: OrderedDict[tuple, Any] = OrderedDict()
        self._used: set[tuple] = set()
        self._most_in_use = 0
        self._counts = {"compiled_elements": 0, "reused_elements": 0, "compiled_members": 0, "reused_members": 0,
                        "evicted_elements": 0, "inspected_bodies": 0, "reused_bodies": 0, "evicted_bodies": 0}
        self._bodies: OrderedDict[str, Any] = OrderedDict()  # (inspected optical bodies by optical_solids.body_key)
        #: Compilations not kept because they read something their key does not name (the key-completeness guard; a test
        #: holds it at zero for every model kind the suite compiles).
        self.unguarded = 0

    @property
    def bound(self) -> int:
        """The most entries held between lowerings, now (automatic: grows with the largest lowering seen)."""

        if self.max_entries is not None:
            return self.max_entries
        return max(AUTOMATIC_FACTOR * self._most_in_use, AUTOMATIC_MINIMUM)

    # Mapping (read-only)
    def __getitem__(self, key: tuple) -> Any:
        return self._entries[key]

    def __iter__(self) -> Iterator[tuple]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def element(self, key: tuple, compile_: Compile, *, member: bool = False) -> Any:
        """The element held under ``key`` (now the most recently used; counted reused), else ``compile_()``'s (counted
        compiled), held when ``compile_`` says it may be and the bound is positive. ``member``: a compound unit's member
        (counted apart from component elements)."""

        kind = "members" if member else "elements"
        self._used.add(key)
        element = self._entries.get(key)
        if element is not None:
            self._entries.move_to_end(key)
            self._counts[f"reused_{kind}"] += 1
            return element
        element, keep = compile_()
        self._counts[f"compiled_{kind}"] += 1
        if not keep:
            self.unguarded += 1
        elif self.max_entries != 0:
            self._entries[key] = element
        return element

    def begin_lowering(self) -> None:
        """A lowering starts: the entries it uses are counted from here."""

        self._used = set()

    def end_lowering(self, completed: bool = True) -> None:
        """A lowering ended (``completed`` or stopped): the bound learns how many entries it used, and the least recently
        used entries are evicted down to the bound."""

        self._most_in_use = max(self._most_in_use, len(self._used))
        self._used = set()
        bound = self.bound
        while len(self._entries) > bound:
            self._entries.popitem(last=False)
            self._counts["evicted_elements"] += 1

    def inspected(self, key: str, make: Callable[[], Any]) -> Any:
        """The inspected optical body held under ``key`` (an ``optical_solids.body_key``; now the most recently used;
        counted reused), else ``make()``'s (counted inspected), held while the bound is positive (``optical_solids.BodyMemo``)."""

        found = self._bodies.get(key)
        if found is not None:
            self._bodies.move_to_end(key)
            self._counts["reused_bodies"] += 1
            return found
        found = make()
        self._counts["inspected_bodies"] += 1
        if self.max_entries != 0:
            self._bodies[key] = found
        return found

    def end_inspection(self) -> None:
        """An optical-solid check ended: the least recently used bodies are evicted down to the bound."""

        bound = self.bound
        while len(self._bodies) > bound:
            self._bodies.popitem(last=False)
            self._counts["evicted_bodies"] += 1

    def counts(self) -> dict[str, int]:
        """``compiled_elements`` / ``reused_elements``: component elements compiled, and taken from the store;
        ``compiled_members`` / ``reused_members``: the same for compound members (a unit taken from the store takes its
        members with it and looks up none); ``evicted_elements``: entries of either kind evicted by the bound;
        ``held_elements``: entries held now; ``compiled_cache_size``: the bound now; ``inspected_bodies`` /
        ``reused_bodies`` / ``evicted_bodies`` / ``held_bodies``: the optical bodies of the solid checks (module docstring)
        inspected, taken from the store, evicted and held now."""

        return {**self._counts, "held_elements": len(self._entries), "compiled_cache_size": self.bound,
                "held_bodies": len(self._bodies)}


class _LatestLowering:
    """A caller's plain dictionary used as ``compiled=``: it holds the entries of the latest lowering made with it (an entry
    that lowering did not use is dropped), each key -> its compiled element."""

    def __init__(self, mapping: MutableMapping[Any, Any]) -> None:
        self.mapping = mapping
        self._used: set[Any] = set()

    def element(self, key: tuple, compile_: Compile, *, member: bool = False) -> Any:
        self._used.add(key)
        element = self.mapping.get(key)
        if element is None:
            element, keep = compile_()
            if keep:
                self.mapping[key] = element
        return element

    def begin_lowering(self) -> None:
        self._used = set()

    def end_lowering(self, completed: bool = True) -> None:
        if completed:  # (a stopped lowering drops nothing, as before)
            for key in [key for key in self.mapping if key not in self._used]:
                del self.mapping[key]
        self._used = set()


def element_store(compiled: Any) -> CompiledElementCache | _LatestLowering | None:
    """What ``lower_project`` keeps compiled elements in: the ``CompiledElementCache`` given, a plain mapping under the
    latest-lowering rule, or nothing (``None``)."""

    if compiled is None or isinstance(compiled, CompiledElementCache):
        return compiled
    return _LatestLowering(compiled)


__all__ = ["AUTOMATIC_FACTOR", "AUTOMATIC_MINIMUM", "COUNT_NAMES", "CompiledElementCache", "Held", "element_store"]
