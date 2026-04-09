"""Shared dependency check for MagiAttention optional integration."""

from __future__ import annotations

from typing import Optional

_magi_available: Optional[bool] = None


def _check_magi():
    """Raise ImportError with install instructions if magi_attention is not available."""
    global _magi_available
    if _magi_available is None:
        try:
            import magi_attention.functional.flex_flash_attn  # noqa: F401

            _magi_available = True
        except ImportError:
            _magi_available = False
    if not _magi_available:
        raise ImportError(
            "flashinfer.ffa requires 'magi_attention' to be installed. "
            "Install it with: pip install magi_attention   "
            "or see https://github.com/SandAI-org/MagiAttention"
        )

