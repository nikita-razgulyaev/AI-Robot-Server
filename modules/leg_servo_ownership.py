"""Offline-tested exclusive ownership policy for the six leg servo channels.

This module is intentionally not wired into ServoController yet: the supplied
server bundle is a patch, and all writers in the complete server are not present.
Integrate at the single ServoController write boundary after full call-graph review.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterable, Optional, FrozenSet

LEG_SERVO_IDS: FrozenSet[int] = frozenset({7, 8, 9, 11, 12, 13})
SAFETY_OWNER = "SAFETY"


@dataclass(frozen=True)
class OwnershipSnapshot:
    owner: Optional[str]
    expires_at: Optional[float]
    generation: int


class OwnershipError(RuntimeError):
    pass


class LegServoOwnership:
    """Lease-based single-writer gate; SAFETY may always preempt.

    Non-leg writes are always allowed by this gate. A writer must call
    authorize_write immediately before mutating command state / emitting a frame.
    Leases use monotonic time and require periodic heartbeat. With no active
    lease, legacy writers remain compatible; once a controller claims the
    legs, every other writer (including full-frame writers) is rejected.
    """

    def __init__(self, lease_seconds: float = 0.5, safety_hold_seconds: float = 3.0,
                 clock: Callable[[], float] = time.monotonic):
        if lease_seconds <= 0 or safety_hold_seconds <= 0:
            raise ValueError("lease_seconds and safety_hold_seconds must be positive")
        self.lease_seconds = float(lease_seconds)
        self.safety_hold_seconds = float(safety_hold_seconds)
        self._clock = clock
        self._lock = threading.RLock()
        self._owner: Optional[str] = None
        self._expires_at: Optional[float] = None
        self._generation = 0
        self._denials = 0
        self._preemptions = 0

    def _expire_if_needed(self, now: float) -> None:
        if self._owner is not None and self._expires_at is not None and now >= self._expires_at:
            self._owner = None
            self._expires_at = None
            self._generation += 1

    def claim(self, owner: str) -> OwnershipSnapshot:
        if not owner or owner == SAFETY_OWNER:
            raise OwnershipError("owner must be a non-empty non-SAFETY identity")
        with self._lock:
            now = self._clock()
            self._expire_if_needed(now)
            if self._owner not in (None, owner):
                raise OwnershipError(f"leg servos owned by {self._owner}")
            self._owner = owner
            self._expires_at = now + self.lease_seconds
            self._generation += 1
            return self.snapshot()

    def heartbeat(self, owner: str) -> OwnershipSnapshot:
        with self._lock:
            now = self._clock()
            self._expire_if_needed(now)
            if self._owner != owner:
                raise OwnershipError("heartbeat rejected: caller does not own leg servos")
            self._expires_at = now + self.lease_seconds
            return self.snapshot()

    def release(self, owner: str) -> bool:
        with self._lock:
            self._expire_if_needed(self._clock())
            if self._owner != owner:
                return False
            self._owner = None
            self._expires_at = None
            self._generation += 1
            return True

    def authorize_write(self, owner: str, channels: Iterable[int]) -> bool:
        """Return True if this write is allowed; safety preempts active owner."""
        channel_set = frozenset(int(ch) for ch in channels)
        if not channel_set.intersection(LEG_SERVO_IDS):
            return True
        with self._lock:
            now = self._clock()
            self._expire_if_needed(now)
            if owner == SAFETY_OWNER:
                if self._owner != SAFETY_OWNER:
                    if self._owner is not None:
                        self._preemptions += 1
                    self._generation += 1
                # Keep a short SAFETY lockout after the emergency write so
                # ordinary commands cannot immediately undo the safe state.
                self._owner = SAFETY_OWNER
                self._expires_at = now + self.safety_hold_seconds
                return True
            if self._owner == owner and self._owner is not None:
                return True
            self._denials += 1
            return False

    @contextmanager
    def write_guard(self, owner: str, channels: Iterable[int]):
        """Hold the gate across the actual mutation to close check/write races.

        All writers touching leg channels must use this context manager around
        both command-state mutation and frame emission. Raises OwnershipError
        instead of allowing a conflicting write.
        """
        channel_set = frozenset(int(ch) for ch in channels)
        with self._lock:
            now = self._clock()
            self._expire_if_needed(now)
            touches_legs = bool(channel_set.intersection(LEG_SERVO_IDS))
            if touches_legs and owner == SAFETY_OWNER:
                if self._owner != SAFETY_OWNER:
                    if self._owner is not None:
                        self._preemptions += 1
                    self._generation += 1
                self._owner = SAFETY_OWNER
                self._expires_at = now + self.safety_hold_seconds
            elif touches_legs and self._owner is not None and self._owner != owner:
                self._denials += 1
                raise OwnershipError(f"leg write denied for {owner}; current owner={self._owner}")
            yield

    def snapshot(self) -> OwnershipSnapshot:
        with self._lock:
            self._expire_if_needed(self._clock())
            return OwnershipSnapshot(self._owner, self._expires_at, self._generation)

    def bump_generation(self) -> int:
        """Явно увеличить generation без смены owner.

        Используется при disconnect устройства / invalidate pending frames,
        чтобы все queued notify/TX с прежним generation были отброшены.
        """
        with self._lock:
            self._generation += 1
            return self._generation

    def stats(self) -> dict:
        with self._lock:
            self._expire_if_needed(self._clock())
            return {"owner": self._owner, "expires_at_monotonic": self._expires_at,
                    "generation": self._generation, "denials": self._denials,
                    "safety_preemptions": self._preemptions}
