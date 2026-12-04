"""Masker interface used by the pseudonymizing relay.

The relay loads one implementation from RELAY_MASKER="module:Class" and builds a single
instance with `Class()` (no arguments) at start-up. The relay may call the methods from
several threads at once, so implementations must be thread-safe (pure functions of their
input are). See README.md.
"""
from __future__ import annotations

from collections import Counter
from typing import Optional, Protocol, runtime_checkable


@runtime_checkable
class Masker(Protocol):
    def mask_text(self, s: str, counts: Optional[Counter] = None) -> str:
        """Replace personal data in any content string (may be JSON text) by placeholders.

        Increments `counts` by category (e.g. person, account, email, dn).
        """
        ...

    def unmask_text(self, s: str, counts: Optional[Counter] = None) -> str:
        """Replace known placeholders in any output string by the real values."""
        ...

    def mask_args(self, s: str, counts: Optional[Counter] = None) -> str:
        """Mask a tool-call `arguments` string (JSON text); result must stay valid JSON."""
        ...

    def unmask_args(self, s: str, counts: Optional[Counter] = None) -> str:
        """Un-mask a tool-call `arguments` string; result must stay valid JSON."""
        ...


REQUIRED_METHODS = ("mask_text", "unmask_text", "mask_args", "unmask_args")


def check_masker(obj: object) -> None:
    """Raise TypeError if `obj` does not provide the four callables of the interface."""
    missing = [m for m in REQUIRED_METHODS if not callable(getattr(obj, m, None))]
    if missing:
        raise TypeError("masker is missing methods: " + ", ".join(missing))
