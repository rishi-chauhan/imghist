"""Shared type aliases."""

from __future__ import annotations

from typing import Any, Literal, TypeAlias

from numpy.typing import ArrayLike, NDArray
from PIL import Image

Channels: TypeAlias = Literal["gray", "rgb"]
"""Which channels to analyse: ``"gray"`` (luma) or ``"rgb"`` (one row per channel)."""

ImageInput: TypeAlias = Image.Image | ArrayLike
"""A PIL image or anything :func:`numpy.asarray` accepts."""

Pixels: TypeAlias = NDArray[Any] | Image.Image
"""Normalised pixels: 8-bit data as an ``L``/``RGB`` image, everything else as an array."""

CHANNEL_NAMES: tuple[str, str, str] = ("r", "g", "b")
