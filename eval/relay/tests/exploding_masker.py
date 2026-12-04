"""A FakeMasker that raises on purpose (tests that the relay fails closed and reports errors cleanly)."""
from __future__ import annotations

from collections import Counter
from typing import Optional

from fake_masker import FakeMasker


class ExplodingMasker(FakeMasker):
    def mask_text(self, s: str, counts: Optional[Counter] = None) -> str:
        if "[explode-mask]" in s:
            raise ValueError("mask failed on purpose")
        return super().mask_text(s, counts)

    def unmask_text(self, s: str, counts: Optional[Counter] = None) -> str:
        if "will explode" in s:
            raise ValueError("unmask failed on purpose")
        return super().unmask_text(s, counts)
