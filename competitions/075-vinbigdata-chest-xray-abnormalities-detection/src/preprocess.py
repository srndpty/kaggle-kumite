"""Grayscale preprocessing for the two registered intensity recipes."""

import hashlib
import io
import math

import numpy as np
from assets import registration
from pydicom import dcmread
from pydicom.dataset import Dataset

type FloatImage = np.ndarray[tuple[int, int], np.dtype[np.float32]]


def normalize(ds: Dataset, *, percentile: bool, extend_known_range: bool = False) -> FloatImage:
    pixels = ds.pixel_array
    bits = int(ds.BitsStored)
    representation = int(ds.PixelRepresentation)
    photo = str(ds.PhotometricInterpretation)
    slope = float(ds.get("RescaleSlope", 1))
    intercept = float(ds.get("RescaleIntercept", 0))
    if (
        pixels.ndim != 2
        or pixels.shape != (ds.Rows, ds.Columns)
        or not np.issubdtype(pixels.dtype, np.integer)
        or not 1 <= bits <= int(ds.BitsAllocated) <= 32
        or representation not in (0, 1)
        or photo not in ("MONOCHROME1", "MONOCHROME2")
        or not math.isfinite(slope)
        or not math.isfinite(intercept)
        or slope == 0
    ):
        raise ValueError("invalid DICOM intensity metadata or pixel shape")
    if "ModalityLUTSequence" in ds:
        raise ValueError("modality LUT is outside the registered linear intensity recipes")
    if representation == 0:
        low, high = 0, 2**bits - 1
    else:
        low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    observed = (int(pixels.min()), int(pixels.max()))
    if extend_known_range:
        if (bits, representation, *observed) != (14, 0, 3, 16903) or int(ds.BitsAllocated) < 15:
            raise ValueError("registered intensity exception no longer matches")
        high = 32767
    if observed[0] < low or observed[1] > high:
        raise ValueError("stored pixels exceed declared range")
    values = pixels.astype(np.float64) * slope + intercept
    if not np.isfinite(values).all():
        raise ValueError("non-finite rescaled intensities")
    if percentile:
        lower, upper = np.percentile(values, (1, 99), method="linear")
    else:
        lower, upper = sorted((low * slope + intercept, high * slope + intercept))
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ValueError("invalid or constant intensity range")
    unit = np.clip((values - lower) / (upper - lower), 0, 1)
    if photo == "MONOCHROME1":
        unit = 1 - unit
    return unit.astype(np.float32)


def normalized_dicom(payload: bytes, *, percentile: bool) -> FloatImage:
    """Use after archive-member verification. Match a measured exception by byte hash."""
    digest = hashlib.sha256(payload).hexdigest()
    exceptions = registration().get("pixel_range_exceptions", [])
    dataset = dcmread(io.BytesIO(payload))
    syntax = str(dataset.file_meta.TransferSyntaxUID)
    if syntax == "1.2.840.10008.1.2.4.90":
        dataset.pixel_array_options(decoding_plugin="pillow")
    elif syntax not in ("1.2.840.10008.1.2", "1.2.840.10008.1.2.1"):
        raise ValueError(f"unregistered DICOM Transfer Syntax: {syntax}")
    return normalize(dataset, percentile=percentile, extend_known_range=digest in exceptions)
