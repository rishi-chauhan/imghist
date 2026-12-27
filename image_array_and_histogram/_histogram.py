"""Histogram core: bin selection, fast counting paths and :func:`get_hist`."""

from __future__ import annotations

import operator
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ._convert import _to_pixels
from ._types import Channels, ImageInput, Pixels

ValueRange = tuple[float, float]

# np.bincount widens its input to 64 bits; doing that in pieces is faster and saves memory.
_CHUNK = 1 << 20


def _check_bins(bins: int) -> int:
    if isinstance(bins, bool):
        raise ValueError(f"bins must be a positive integer, got {bins!r}")
    try:
        n = operator.index(bins)
    except TypeError:
        raise ValueError(f"bins must be a positive integer, got {bins!r}") from None
    if n <= 0:
        raise ValueError(f"bins must be a positive integer, got {bins!r}")
    return n


def _check_range(value_range: ValueRange) -> ValueRange:
    try:
        lo, hi = (float(v) for v in value_range)
    except (TypeError, ValueError):
        raise ValueError(f"value_range must be a (low, high) pair, got {value_range!r}") from None
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError(f"value_range must be finite with low < high, got {value_range!r}")
    return lo, hi


def dtype_of(pixels: Pixels) -> np.dtype[Any]:
    """Return the pixel dtype; images returned by ``_to_pixels`` are always 8-bit."""
    return np.dtype(np.uint8) if isinstance(pixels, Image.Image) else pixels.dtype


def _is_dtype_range(dtype: np.dtype[Any]) -> bool:
    """Whether the default range of ``dtype`` is fixed (not data-dependent)."""
    return dtype in (np.uint8, np.uint16)


def default_range(pixels: Pixels) -> ValueRange:
    """Return the default histogram range for ``pixels``.

    uint8 -> (0, 256); uint16 -> (0, 65536); other integers -> (min, max + 1);
    floats -> (0, 1) if all data lies in [0, 1], otherwise (min, max).
    """
    if isinstance(pixels, Image.Image) or pixels.dtype == np.uint8:
        return 0.0, 256.0
    if pixels.dtype == np.uint16:
        return 0.0, 65536.0
    if pixels.size == 0:
        return 0.0, 1.0
    lo, hi = float(pixels.min()), float(pixels.max())
    if pixels.dtype.kind in "iu":
        return lo, hi + 1.0
    if lo >= 0.0 and hi <= 1.0:
        return 0.0, 1.0
    if lo == hi:  # same widening rule as np.histogram
        return lo - 0.5, hi + 0.5
    return lo, hi


def _rebin(value_counts: NDArray[np.int64], bins: int, lo: float, hi: float) -> NDArray[np.int64]:
    """Turn counts of the values 0, 1, 2, ... into ``bins`` equal bins over ``[lo, hi]``."""
    n = value_counts.size
    if lo == 0 and hi == n and n % bins == 0:
        whole: NDArray[np.int64] = value_counts.reshape(bins, -1).sum(axis=1)
        return whole
    hist: NDArray[Any] = np.histogram(np.arange(n), bins, (lo, hi), weights=value_counts)[0]
    return hist.astype(np.int64, copy=False)


def _counts_1d(arr: NDArray[Any], bins: int, lo: float, hi: float) -> NDArray[np.int64]:
    """Count a 1-D array exactly like ``np.histogram(arr, bins, (lo, hi))[0]``.

    Bins are half-open except the last, which includes ``hi``; values outside
    the range are ignored.
    """
    if arr.dtype == np.uint16:
        values = np.zeros(65536, dtype=np.int64)
        for i in range(0, arr.size, _CHUNK):
            values += np.bincount(arr[i : i + _CHUNK], minlength=65536)
        return _rebin(values, bins, lo, hi)
    hist: NDArray[np.intp] = np.histogram(arr, bins=bins, range=(lo, hi))[0]
    return hist.astype(np.int64, copy=False)


def _histogram_with_edges(
    pixels: Pixels, bins: int, value_range: ValueRange
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Histogram the output of ``_to_pixels``.

    Returns counts of shape ``(bins,)`` or ``(3, bins)`` and ``bins + 1`` edges.
    """
    lo, hi = value_range
    if isinstance(pixels, Image.Image):
        values = np.array(pixels.histogram(), dtype=np.int64).reshape(-1, 256)
        counts = np.stack([_rebin(v, bins, lo, hi) for v in values])
        if pixels.mode == "L":
            counts = counts[0]
    elif pixels.ndim == 2:
        counts = _counts_1d(pixels.ravel(), bins, lo, hi)
    else:  # one channel at a time keeps memory low
        counts = np.stack([_counts_1d(pixels[..., i].ravel(), bins, lo, hi) for i in range(3)])
    return counts, np.linspace(lo, hi, bins + 1)


def _density(counts: NDArray[np.int64]) -> NDArray[np.float64]:
    totals = counts.sum(axis=-1, keepdims=True)
    out = np.zeros(counts.shape, dtype=np.float64)
    np.divide(counts, totals, out=out, where=totals > 0)
    return out


def get_hist(
    image: ImageInput,
    *,
    channels: Channels = "gray",
    bins: int = 256,
    value_range: tuple[float, float] | None = None,
    density: bool = False,
) -> NDArray[np.int64] | NDArray[np.float64]:
    """Compute the histogram of an image.

    Parameters
    ----------
    image : PIL.Image.Image or array-like
        A PIL image, an (H, W) array, or an (H, W, 3/4) RGB(A) array (alpha is
        ignored). 8-bit, 16-bit, other integer and float data are supported.
    channels : {"gray", "rgb"}, default "gray"
        ``"gray"`` histograms the luma; ``"rgb"`` histograms each channel.
    bins : int, default 256
        Number of equal-width bins.
    value_range : (float, float), optional
        The ``(low, high)`` range covered by the bins. Defaults depend on the
        dtype: uint8 -> (0, 256), uint16 -> (0, 65536), other integers ->
        (min, max + 1) of the data, floats -> (0, 1) when all data is in
        [0, 1], otherwise (min, max). Values outside the range are ignored,
        as in :func:`numpy.histogram`.
    density : bool, default False
        Return each histogram divided by its total (float64, sums to 1). An
        empty histogram gives all zeros.

    Returns
    -------
    numpy.ndarray
        int64 counts (float64 when ``density=True``) of shape ``(bins,)`` for
        ``"gray"`` or ``(3, bins)`` for ``"rgb"`` (rows R, G, B). Bin edges are
        ``np.linspace(low, high, bins + 1)``; bins are half-open except the
        last, which includes ``high``.

    Raises
    ------
    ValueError
        For invalid shapes, ``bins``, ``value_range`` or ``channels``, NaN/inf
        values, or ``channels="rgb"`` on single-band input.
    TypeError
        For non-numeric arrays.
    """
    n_bins = _check_bins(bins)
    pixels = _to_pixels(image, channels)
    rng = default_range(pixels) if value_range is None else _check_range(value_range)
    counts, _ = _histogram_with_edges(pixels, n_bins, rng)
    return _density(counts) if density else counts
