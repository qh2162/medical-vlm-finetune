"""Render the largest-tumor axial slice per patient from NSCLC-Radiomics DICOM.

Two input conditions, matching the companion medical-vlm-eval study:
- ``contour``: soft-tissue window + red GTV contour + 5 cm scale bar
  (exactly what the zero-shot VLM saw).
- ``raw``: soft-tissue window only, no contour, no scale bar --
  i.e. contour-free, but **not annotation-free**: in both conditions
  the slice itself is selected using the expert GTV annotation (the
  slice of maximum tumor cross-sectional area). That is oracle slice
  selection: the tumor is guaranteed present and maximally visible,
  search/localization-in-volume is removed, and tumor z-location and
  maximal-area information leak into every ``raw`` result. Read
  ``raw`` numbers as performance *given* the GTV-selected slice, not
  scan-level raw performance; the contour-vs-raw delta isolates only
  the drawn contour plus scale bar (removed together, so confounded),
  conditional on annotation-assisted slice selection. A deployable
  pipeline would need automatic slice selection, whose errors are
  not measured here.

Ground truth (segmented volume, survival, Cox risk) comes from the
feature/clinical tables, never from the rendered image.
"""
from __future__ import annotations

import csv
import glob
from pathlib import Path

import numpy as np


def load_volume_and_mask(
    dicom_dir: Path, series_list_csv: Path, patient_id: str
) -> tuple[np.ndarray, np.ndarray, list[float], float]:
    """Load one patient's CT volume and GTV mask from DICOM.

    Args:
        dicom_dir: Directory holding one sub-directory per series UID.
        series_list_csv: TCIA series list with ``PatientID``,
            ``Modality``, and ``SeriesInstanceUID`` columns.
        patient_id: Patient to load, e.g. ``"LUNG1-001"``.

    Returns:
        ``(volume, mask, pixel_spacing, dz)`` where ``volume`` is HU as
        float32 ``[row, col, z]``, ``mask`` is the boolean GTV mask of
        the same shape, ``pixel_spacing`` is ``[row_mm, col_mm]``, and
        ``dz`` is the median slice spacing in mm.

    Raises:
        FileNotFoundError: If the patient has no CT/RTSTRUCT series in
            the list, or the DICOM files are missing on disk.
    """
    import pydicom
    from skimage.draw import polygon as draw_polygon

    with open(series_list_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("PatientID") == patient_id]
    ct = [r for r in rows if r.get("Modality") == "CT"]
    rt = [r for r in rows if r.get("Modality") == "RTSTRUCT"]
    if not ct or not rt:
        raise FileNotFoundError(f"{patient_id}: CT/RTSTRUCT not in series list")
    files = sorted(glob.glob(str(dicom_dir / ct[0]["SeriesInstanceUID"] / "*.dcm")))
    rt_files = sorted(glob.glob(str(dicom_dir / rt[0]["SeriesInstanceUID"] / "*.dcm")))
    if not files or not rt_files:
        raise FileNotFoundError(f"{patient_id}: DICOM missing under {dicom_dir}")
    slices = [pydicom.dcmread(f) for f in files]
    slices.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    sop = {str(d.SOPInstanceUID): i for i, d in enumerate(slices)}
    d0 = slices[0]
    mask = np.zeros((int(d0.Rows), int(d0.Columns), len(slices)), bool)
    rt_ds = pydicom.dcmread(rt_files[0])
    names = {int(x.ROINumber): str(x.ROIName) for x in rt_ds.StructureSetROISequence}
    for rc in rt_ds.ROIContourSequence:
        name = names.get(int(rc.ReferencedROINumber), "")
        if not any(k in name.lower() for k in ("gtv", "tumor", "tumour")):
            continue
        for contour in getattr(rc, "ContourSequence", []):
            try:
                uid = str(contour.ContourImageSequence[0].ReferencedSOPInstanceUID)
            except Exception:
                continue
            if uid not in sop:
                continue
            z = sop[uid]
            d = slices[z]
            ipp = np.array(d.ImagePositionPatient, float)
            ps = np.array(d.PixelSpacing, float)
            pts = np.array(contour.ContourData, float).reshape(-1, 3)
            col = (pts[:, 0] - ipp[0]) / ps[1]
            row = (pts[:, 1] - ipp[1]) / ps[0]
            rr, cc = draw_polygon(row, col, shape=mask.shape[:2])
            mask[rr, cc, z] = True
    vol = np.stack(
        [d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
         + float(getattr(d, "RescaleIntercept", 0)) for d in slices], axis=-1)
    ps = [float(x) for x in d0.PixelSpacing]
    zs = sorted(float(d.ImagePositionPatient[2]) for d in slices)
    dz = float(np.median(np.diff(zs))) if len(zs) > 1 else 1.0
    return vol, mask, ps, abs(dz)


def largest_slice_rgb(
    vol: np.ndarray,
    mask: np.ndarray,
    ps: list[float],
    condition: str = "contour",
    size: int = 512,
) -> np.ndarray:
    """Render the largest-tumor-area axial slice as uint8 RGB.

    Args:
        vol: HU volume ``[row, col, z]`` from :func:`load_volume_and_mask`.
        mask: Boolean GTV mask of the same shape.
        ps: Pixel spacing ``[row_mm, col_mm]`` (for the scale bar).
        condition: ``"contour"`` (red GTV outline + 5 cm scale bar, as
            shown to the zero-shot VLM) or ``"raw"`` (contour-free
            windowed slice). Both render the GTV-selected
            largest-tumor slice; see the module docstring.
        size: Output height/width in pixels.

    Returns:
        uint8 array ``[size, size, 3]``, soft-tissue windowed
        (WL 40 / WW 400).

    Raises:
        ValueError: If ``condition`` is neither ``"contour"`` nor
            ``"raw"``, or the mask is empty (no largest-tumor slice
            exists; previously slice 0 was rendered silently).
    """
    from PIL import Image, ImageDraw
    from scipy import ndimage

    if not mask.any():
        raise ValueError("empty GTV mask: no largest-tumor slice")
    z = int(np.argmax(mask.sum(axis=(0, 1))))
    img, m = vol[:, :, z], mask[:, :, z]
    lo, hi = 40 - 200, 40 + 200  # soft-tissue window WL40/WW400
    gray = np.clip((img - lo) / (hi - lo), 0, 1)
    rgb = np.stack([gray] * 3, axis=-1)
    if condition == "contour":
        edge = m & ~ndimage.binary_erosion(m)
        rgb[edge] = [1.0, 0.1, 0.1]
    elif condition != "raw":
        raise ValueError(condition)
    pil = Image.fromarray((rgb * 255).astype(np.uint8)).resize(
        (size, size), Image.BILINEAR)
    if condition == "contour":
        draw = ImageDraw.Draw(pil)
        width_mm = vol.shape[1] * ps[1]
        bar_px = int(50.0 / width_mm * size)
        x0, y0 = 16, size - 24
        draw.rectangle([x0, y0, x0 + bar_px, y0 + 5], fill=(255, 255, 0))
        draw.text((x0, y0 - 14), "5 cm", fill=(255, 255, 0))
    return np.asarray(pil)
