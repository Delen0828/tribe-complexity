"""Simulate image responses and independently decode saved cortical signals."""

from ._decoder import decode
from ._responses import simulate

__all__ = ["simulate", "decode"]
