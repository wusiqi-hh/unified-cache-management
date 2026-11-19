"""Eviction / admission policies for the cache-sim simulator.

Every policy implements the same narrow interface::

    policy = LRUPolicy(capacity)
    hit = policy.access(block_id, size=1)   # True if the block was resident

``capacity`` and ``size`` share the same unit — blocks in block-level mode and
bytes in byte-level mode — so one policy implementation works for both. A
policy is *online* (it sees one access at a time) with the exception of
:class:`BeladyOptPolicy`, which is an offline oracle used as an upper bound on
the hit rate any real policy can achieve.

The registry in :data:`POLICIES` maps a policy name to a zero-argument factory,
which the CLI and :func:`get_policy` use for lazy construction.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict, deque
from typing import Callable, Dict, List, Optional, Sequence

from .errors import UnknownPolicyError
from .model import AccessKind, Record

INF = float("inf")


class Policy(ABC):
    """Abstract base class for a cache eviction/admission policy."""

    #: Short human-readable name (set by each subclass).
    name: str = "base"

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = capacity
        self._sizes: Dict[str, int] = {}
        self._used = 0

    # -- shared bookkeeping --------------------------------------------------

    @property
    def used(self) -> int:
        """Total size (in capacity units) currently resident."""
        return self._used

    @property
    def resident_count(self) -> int:
        """Number of resident blocks."""
        return len(self._sizes)

    def __contains__(self, block_id: str) -> bool:
        return block_id in self._sizes

    def _record_insert(self, block_id: str, size: int) -> None:
        self._sizes[block_id] = size
        self._used += size

    def _record_evict(self, block_id: str) -> None:
        self._used -= self._sizes.pop(block_id)

    # -- interface -----------------------------------------------------------

    @abstractmethod
    def access(self, block_id: str, size: int = 1) -> bool:
        """Process one access; return True on a hit, False on a miss."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all resident state (keeps ``capacity``)."""


class _SizeGuardMixin:
    """Mixin guarding against single blocks larger than the whole cache."""

    def _oversized(self, size: int) -> bool:
        return size > self.capacity


# ---------------------------------------------------------------------------
# Recency policies
# ---------------------------------------------------------------------------


class LRUPolicy(_SizeGuardMixin, Policy):
    """Least-recently-used eviction (classic)."""

    name = "lru"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._order: OrderedDict[str, None] = OrderedDict()

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        if block_id in self._order:
            self._order.move_to_end(block_id)
            return True
        if self._oversized(size):
            return False
        self._order[block_id] = None
        self._record_insert(block_id, size)
        while self._used > self.capacity and self._order:
            victim, _ = self._order.popitem(last=False)
            self._record_evict(victim)
        return False

    def reset(self) -> None:
        self._order.clear()
        self._sizes.clear()
        self._used = 0


class FIFOPolicy(_SizeGuardMixin, Policy):
    """First-in-first-out eviction (no recency update on hit)."""

    name = "fifo"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._order: OrderedDict[str, None] = OrderedDict()

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        if block_id in self._order:
            return True
        if self._oversized(size):
            return False
        self._order[block_id] = None
        self._record_insert(block_id, size)
        while self._used > self.capacity and self._order:
            victim, _ = self._order.popitem(last=False)
            self._record_evict(victim)
        return False

    def reset(self) -> None:
        self._order.clear()
        self._sizes.clear()
        self._used = 0


class ClockPolicy(_SizeGuardMixin, Policy):
    """Second-chance CLOCK: reference bit + circular scan."""

    name = "clock"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._ref: Dict[str, bool] = {}
        self._queue: deque = deque()  # resident blocks in insertion order
        self._hand = 0

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        if block_id in self._ref:
            self._ref[block_id] = True
            return True
        if self._oversized(size):
            return False
        self._record_insert(block_id, size)
        self._ref[block_id] = True
        self._queue.append(block_id)
        self._evict_to_fit()
        return False

    def _evict_to_fit(self) -> None:
        while self._used > self.capacity and self._queue:
            # Scan the circular queue starting from the clock hand.
            victim = self._scan()
            if victim is None:
                break
            self._queue.remove(victim)
            del self._ref[victim]
            self._record_evict(victim)

    def _scan(self) -> Optional[str]:
        """Advance the clock hand to the next block with reference bit 0."""
        n = len(self._queue)
        for _ in range(n):
            block = self._queue[self._hand % n]
            if not self._ref.get(block, False):
                self._hand = (self._hand + 1) % n
                return block
            self._ref[block] = False  # give it a second chance
            self._hand = (self._hand + 1) % n
        # All reference bits were set; clear them and evict the first block.
        self._hand = 0
        block = self._queue[0]
        return block

    def reset(self) -> None:
        self._ref.clear()
        self._queue.clear()
        self._sizes.clear()
        self._used = 0
        self._hand = 0


class RandomPolicy(_SizeGuardMixin, Policy):
    """Random eviction (baseline / anti-LRU)."""

    name = "random"

    def __init__(self, capacity: int, seed: int | None = None) -> None:
        super().__init__(capacity)
        self._rng = random.Random(seed)
        self._resident: Dict[str, None] = {}

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        if block_id in self._resident:
            return True
        if self._oversized(size):
            return False
        self._record_insert(block_id, size)
        self._resident[block_id] = None
        while self._used > self.capacity and self._resident:
            victim = self._rng.choice(list(self._resident))
            del self._resident[victim]
            self._record_evict(victim)
        return False

    def reset(self) -> None:
        self._resident.clear()
        self._sizes.clear()
        self._used = 0


class SLRUPolicy(_SizeGuardMixin, Policy):
    """Segmented LRU: a protected segment and a probationary segment."""

    name = "slru"

    def __init__(self, capacity: int, protected_ratio: float = 0.8) -> None:
        super().__init__(capacity)
        self.protected_ratio = min(1.0, max(0.0, protected_ratio))
        self._protected: OrderedDict[str, None] = OrderedDict()
        self._probation: OrderedDict[str, None] = OrderedDict()

    def _protected_capacity(self) -> int:
        return max(1, int(self.capacity * self.protected_ratio))

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        if block_id in self._protected:
            self._protected.move_to_end(block_id)
            return True
        if block_id in self._probation:
            # Promote to protected; demote protected LRU if over its budget.
            del self._probation[block_id]
            self._protected[block_id] = None
            self._demote_protected()
            return True
        if self._oversized(size):
            return False
        self._record_insert(block_id, size)
        self._probation[block_id] = None
        while self._used > self.capacity and self._probation:
            victim, _ = self._probation.popitem(last=False)
            self._record_evict(victim)
        # If probation is empty but we still overflow (protected holds the
        # slack), evict from protected as a fallback.
        while self._used > self.capacity and self._protected:
            victim, _ = self._protected.popitem(last=False)
            self._record_evict(victim)
        return False

    def _demote_protected(self) -> None:
        while (
            len(self._protected) > self._protected_capacity() and self._protected
        ):
            victim, _ = self._protected.popitem(last=False)
            self._probation[victim] = None

    def reset(self) -> None:
        self._protected.clear()
        self._probation.clear()
        self._sizes.clear()
        self._used = 0


class TwoQPolicy(_SizeGuardMixin, Policy):
    """2Q: FIFO (A1in) + ghost FIFO (A1out) + main LRU (Am)."""

    name = "2q"

    def __init__(self, capacity: int, kin_ratio: float = 0.25) -> None:
        super().__init__(capacity)
        self.kin_ratio = min(1.0, max(0.0, kin_ratio))
        self._a1in: OrderedDict[str, None] = OrderedDict()
        self._a1out: OrderedDict[str, None] = OrderedDict()
        self._am: OrderedDict[str, None] = OrderedDict()

    def _kin_capacity(self) -> int:
        return max(1, int(self.capacity * self.kin_ratio))

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        if block_id in self._am:
            self._am.move_to_end(block_id)
            return True
        if block_id in self._a1in:
            # Promote from FIFO to main.
            del self._a1in[block_id]
            self._am[block_id] = None
            self._trim_main()
            return True
        if block_id in self._a1out:
            # Ghost hit: promote straight into main (a known re-access).
            del self._a1out[block_id]
            if self._oversized(size):
                return False
            self._record_insert(block_id, size)
            self._am[block_id] = None
            self._trim_main()
            return False
        if self._oversized(size):
            return False
        self._record_insert(block_id, size)
        self._a1in[block_id] = None
        # Keep A1in within its budget: demote its oldest resident to the ghost.
        while len(self._a1in) > self._kin_capacity() and self._a1in:
            oldest, _ = self._a1in.popitem(last=False)
            self._a1out[oldest] = None
            self._record_evict(oldest)
        self._trim_ghost()
        self._trim_overflow()
        return False

    def _trim_main(self) -> None:
        while self._used > self.capacity and self._am:
            victim, _ = self._am.popitem(last=False)
            self._record_evict(victim)

    def _trim_ghost(self) -> None:
        # Bound the ghost to capacity entries.
        while len(self._a1out) > self.capacity and self._a1out:
            self._a1out.popitem(last=False)

    def _trim_overflow(self) -> None:
        while self._used > self.capacity and self._a1in:
            victim, _ = self._a1in.popitem(last=False)
            self._record_evict(victim)

    def reset(self) -> None:
        self._a1in.clear()
        self._a1out.clear()
        self._am.clear()
        self._sizes.clear()
        self._used = 0


class ARCPolicy(_SizeGuardMixin, Policy):
    """Adaptive Replacement Cache (Megiddo & Modha 2003).

    Maintains two resident LRU lists (T1 recency, T2 frequency) and two ghost
    lists (B1, B2). The target size ``p`` of T1 adapts on ghost hits, giving
    ARC its self-tuning behaviour across recency- and frequency-heavy traces.
    """

    name = "arc"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._p = 0
        self._t1: OrderedDict[str, None] = OrderedDict()
        self._t2: OrderedDict[str, None] = OrderedDict()
        self._b1: OrderedDict[str, None] = OrderedDict()
        self._b2: OrderedDict[str, None] = OrderedDict()

    def _replace(self, in_b2: bool) -> None:
        promote_from_t1 = bool(self._t1) and (
            (in_b2 and len(self._t1) == self._p) or len(self._t1) > self._p
        )
        if promote_from_t1:
            victim, _ = self._t1.popitem(last=False)
            self._b1[victim] = None
            self._b1.move_to_end(victim)
            self._record_evict(victim)
        else:
            victim, _ = self._t2.popitem(last=False)
            self._b2[victim] = None
            self._b2.move_to_end(victim)
            self._record_evict(victim)

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        if block_id in self._t1 or block_id in self._t2:
            # Hit: move to MRU of T2.
            if block_id in self._t1:
                del self._t1[block_id]
            else:
                del self._t2[block_id]
            self._t2[block_id] = None
            return True

        if self._oversized(size):
            return False

        if block_id in self._b1:
            # Miss in ghost B1 -> increase target for T1.
            self._p = min(self.capacity, self._p + max(1, len(self._b2) // max(1, len(self._b1))))
            del self._b1[block_id]
            self._record_insert(block_id, size)
            self._replace(in_b2=False)
            self._t2[block_id] = None
            self._trim_b()
            return False

        if block_id in self._b2:
            # Miss in ghost B2 -> decrease target for T1.
            self._p = max(0, self._p - max(1, len(self._b1) // max(1, len(self._b2))))
            del self._b2[block_id]
            self._record_insert(block_id, size)
            self._replace(in_b2=True)
            self._t2[block_id] = None
            self._trim_b()
            return False

        # New block: case IV of the paper.
        total = len(self._t1) + len(self._t2)
        if total == self.capacity:
            if len(self._t1) < self.capacity:
                if self._b1:
                    self._b1.popitem(last=False)
                self._record_insert(block_id, size)
                self._replace(in_b2=False)
            else:
                # T1 is full; drop its LRU (do not track in ghost).
                victim, _ = self._t1.popitem(last=False)
                self._record_evict(victim)
                self._record_insert(block_id, size)
        else:
            if len(self._t1) + len(self._b1) == self.capacity:
                if len(self._t1) < self.capacity:
                    if self._b1:
                        self._b1.popitem(last=False)
                    self._record_insert(block_id, size)
                    self._replace(in_b2=False)
                else:
                    victim, _ = self._t1.popitem(last=False)
                    self._record_evict(victim)
                    self._record_insert(block_id, size)
            elif len(self._t1) + len(self._t2) + len(self._b1) + len(self._b2) >= self.capacity:
                if len(self._t1) + len(self._t2) + len(self._b1) + len(self._b2) >= 2 * self.capacity:
                    if self._b2:
                        self._b2.popitem(last=False)
                self._record_insert(block_id, size)
                self._replace(in_b2=False)
            else:
                self._record_insert(block_id, size)

        self._t1[block_id] = None
        self._trim_b()
        return False

    def _trim_b(self) -> None:
        # Keep ghost lists bounded to capacity each (defensive).
        while len(self._b1) > self.capacity:
            self._b1.popitem(last=False)
        while len(self._b2) > self.capacity:
            self._b2.popitem(last=False)

    def reset(self) -> None:
        self._p = 0
        self._t1.clear()
        self._t2.clear()
        self._b1.clear()
        self._b2.clear()
        self._sizes.clear()
        self._used = 0


# ---------------------------------------------------------------------------
# Frequency / cost policies
# ---------------------------------------------------------------------------


class LFUPolicy(_SizeGuardMixin, Policy):
    """Least-frequently-used with O(1) eviction via frequency buckets."""

    name = "lfu"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._freq: Dict[str, int] = {}
        self._buckets: Dict[int, OrderedDict[str, None]] = defaultdict(OrderedDict)
        self._min_freq = 0

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        if block_id in self._freq:
            self._touch(block_id)
            return True
        if self._oversized(size):
            return False
        self._record_insert(block_id, size)
        self._freq[block_id] = 1
        self._buckets[1][block_id] = None
        self._min_freq = 1
        while self._used > self.capacity and self._freq:
            self._evict_one()
        return False

    def _touch(self, block_id: str) -> None:
        freq = self._freq[block_id]
        del self._buckets[freq][block_id]
        if not self._buckets[freq]:
            self._buckets.pop(freq, None)
            if freq == self._min_freq:
                self._min_freq += 1
        self._freq[block_id] = freq + 1
        self._buckets[freq + 1][block_id] = None

    def _evict_one(self) -> None:
        # Advance min_freq to the next non-empty bucket.
        while self._min_freq not in self._buckets or not self._buckets[self._min_freq]:
            self._min_freq += 1
        bucket = self._buckets[self._min_freq]
        victim, _ = bucket.popitem(last=False)
        if not bucket:
            self._buckets.pop(self._min_freq, None)
        self._record_evict(victim)
        del self._freq[victim]

    def reset(self) -> None:
        self._freq.clear()
        self._buckets.clear()
        self._sizes.clear()
        self._used = 0
        self._min_freq = 0


class LFUDAPolicy(_SizeGuardMixin, Policy):
    """LFU with Dynamic Aging: a global age counter offsets stale frequencies.

    A block's effective key is ``frequency + age``; new blocks start at
    ``frequency = 1`` and the age increments on every access, so old blocks'
    historical frequencies decay relative to fresh ones (Arlitt et al. 1999).
    """

    name = "lfuda"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._freq: Dict[str, int] = {}
        self._age = 0
        self._insertion: Dict[str, int] = {}

    def _key(self, block_id: str) -> int:
        return self._freq[block_id] + self._age

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        self._age += 1
        if block_id in self._freq:
            self._freq[block_id] += 1
            return True
        if self._oversized(size):
            return False
        self._record_insert(block_id, size)
        self._freq[block_id] = 1
        self._insertion[block_id] = self._age
        while self._used > self.capacity and self._freq:
            self._evict_one()
        return False

    def _evict_one(self) -> None:
        # Evict the block with the smallest effective key (freq + age); ties
        # broken by oldest insertion.
        victim = min(
            self._freq,
            key=lambda b: (self._key(b), self._insertion.get(b, 0)),
        )
        self._record_evict(victim)
        del self._freq[victim]
        self._insertion.pop(victim, None)

    def reset(self) -> None:
        self._freq.clear()
        self._insertion.clear()
        self._sizes.clear()
        self._used = 0
        self._age = 0


class _CostPolicy(_SizeGuardMixin, Policy):
    """Shared machinery for Greedy-Dual style cost policies."""

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._clock = 0  # inflation value (L in the literature)
        self._value: Dict[str, float] = {}
        self._freq: Dict[str, int] = {}

    def _evict_to_fit(self) -> None:
        while self._used > self.capacity and self._value:
            victim = min(self._value, key=lambda b: self._value[b])
            self._clock = self._value[victim]
            self._record_evict(victim)
            del self._value[victim]
            self._freq.pop(victim, None)

    def reset(self) -> None:
        self._clock = 0
        self._value.clear()
        self._freq.clear()
        self._sizes.clear()
        self._used = 0


class GDSizePolicy(_CostPolicy):
    """Greedy-Dual Size: value = inflation + size, refreshed on hit."""

    name = "gdsize"

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        if block_id in self._value:
            self._value[block_id] = self._clock + size
            return True
        if self._oversized(size):
            return False
        self._record_insert(block_id, size)
        self._value[block_id] = self._clock + size
        self._freq[block_id] = 1
        self._evict_to_fit()
        return False


class GDSFPolicy(_CostPolicy):
    """Greedy-Dual Size with Frequency: value = inflation + size * frequency."""

    name = "gdsf"

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        if block_id in self._value:
            freq = self._freq.get(block_id, 0) + 1
            self._freq[block_id] = freq
            self._value[block_id] = self._clock + size * freq
            return True
        if self._oversized(size):
            return False
        self._record_insert(block_id, size)
        self._freq[block_id] = 1
        self._value[block_id] = self._clock + size
        self._evict_to_fit()
        return False


# ---------------------------------------------------------------------------
# Offline oracle
# ---------------------------------------------------------------------------


class BeladyOptPolicy(_SizeGuardMixin, Policy):
    """Bélády's optimal offline algorithm (MIN).

    Evicts the resident block whose *next* use is farthest in the future — the
    provably optimal policy given full knowledge of the trace. Used as an upper
    bound; requires the whole trace up front via ``records``.
    """

    name = "belady"

    def __init__(self, capacity: int, records: Optional[Sequence[Record]] = None) -> None:
        super().__init__(capacity)
        self._records: List[Record] = list(records) if records is not None else []
        self._future: Dict[str, deque] = defaultdict(deque)
        self._resident: Dict[str, float] = {}  # block -> next-use position
        if self._records:
            self._build_lookahead()

    def prime(self, records: Sequence[Record]) -> None:
        """(Re)build the look-ahead table from a full trace."""
        self._records = list(records)
        self.reset()

    def _build_lookahead(self) -> None:
        # Each block gets a deque of *occurrence positions* (indices into the
        # access stream). Positions are monotonically increasing, so the tail
        # of a deque is a correct total order for "next use". DELETE records
        # are excluded because the simulator never calls ``access`` for them,
        # which keeps occurrence consumption perfectly aligned with the engine.
        positions: Dict[str, deque] = defaultdict(deque)
        for index, record in enumerate(self._records):
            if record.kind is AccessKind.DELETE:
                continue
            positions[record.block_id].append(index)
        self._future = positions

    def access(self, block_id: str, size: int = 1) -> bool:
        size = max(1, int(size))
        queue = self._future.get(block_id)
        if not queue:
            # No future occurrence (never referenced / trace exhausted).
            return False
        queue.popleft()  # consume this occurrence
        next_use = queue[0] if queue else INF

        if block_id in self._resident:
            self._resident[block_id] = next_use
            return True
        if self._oversized(size):
            return False
        self._record_insert(block_id, size)
        self._resident[block_id] = next_use
        while self._used > self.capacity and len(self._resident) > 1:
            victim = max(self._resident, key=lambda b: self._resident[b])
            self._record_evict(victim)
            del self._resident[victim]
        if self._used > self.capacity:
            # A single block larger than capacity cannot be cached.
            self._record_evict(block_id)
            del self._resident[block_id]
        return False

    def reset(self) -> None:
        # Rebuild the consumed look-ahead queues so the policy is reusable.
        self._future = defaultdict(deque)
        if self._records:
            self._build_lookahead()
        self._resident.clear()
        self._sizes.clear()
        self._used = 0


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


#: name -> (factory: callable(capacity, **kwargs) -> Policy, description)
POLICIES: Dict[str, tuple] = {}


def register_policy(name: str, description: str) -> Callable:
    """Class decorator registering a policy under ``name``."""

    def decorator(cls) -> type:
        cls.name = name
        POLICIES[name] = (cls, description)
        return cls

    return decorator


def _register_builtin_policies() -> None:
    if POLICIES:
        return
    register_policy("lru", "least-recently-used")(LRUPolicy)
    register_policy("fifo", "first-in-first-out")(FIFOPolicy)
    register_policy("clock", "second-chance CLOCK")(ClockPolicy)
    register_policy("random", "random eviction baseline")(RandomPolicy)
    register_policy("slru", "segmented LRU (protected + probationary)")(SLRUPolicy)
    register_policy("2q", "2Q: FIFO + ghost FIFO + main LRU")(TwoQPolicy)
    register_policy("arc", "adaptive replacement cache")(ARCPolicy)
    register_policy("lfu", "least-frequently-used")(LFUPolicy)
    register_policy("lfuda", "LFU with dynamic aging")(LFUDAPolicy)
    register_policy("gdsize", "greedy-dual size")(GDSizePolicy)
    register_policy("gdsf", "greedy-dual size with frequency")(GDSFPolicy)
    register_policy("belady", "Bélády's optimal offline oracle (MIN)")(BeladyOptPolicy)


def policy_names() -> List[str]:
    """Return registered policy names, sorted (``belady`` last)."""
    _register_builtin_policies()
    names = sorted(POLICIES)
    if "belady" in names:
        names.remove("belady")
        names.append("belady")
    return names


def policy_description(name: str) -> str:
    """Return the one-line description for a policy."""
    _register_builtin_policies()
    if name not in POLICIES:
        raise UnknownPolicyError(name, policy_names())
    return POLICIES[name][1]


def get_policy(
    name: str,
    capacity: int,
    *,
    records: Optional[Sequence[Record]] = None,
    seed: int | None = None,
) -> Policy:
    """Construct a policy by name.

    Args:
        name: Policy name (see :func:`policy_names`).
        capacity: Cache capacity in blocks or bytes.
        records: Full trace, required by (and only used for) ``belady``.
        seed: Determinism seed for the ``random`` policy.
    """
    _register_builtin_policies()
    if name not in POLICIES:
        raise UnknownPolicyError(name, policy_names())
    factory, _ = POLICIES[name]
    if name == "belady":
        return factory(capacity, records=records)  # type: ignore[call-arg]
    if name == "random":
        return factory(capacity, seed=seed)  # type: ignore[call-arg]
    return factory(capacity)  # type: ignore[call-arg]