"""Scale-bar reading: the bar is found by analysing image rows and columns, its label by OCR.

A scale bar is a long, thin, straight band of uniform colour that stands out from
its background. Each row of the (downsampled) grey-level image is scanned for long
runs of pixels darker, or lighter, than their vertical neighbourhood (morphological
top-hat with a vertical element); runs with the same ends on consecutive rows form a
candidate bar. Columns are scanned likewise for vertical bars. Nothing is trained.

The best candidates are then checked by their label: EasyOCR reads the area around
the bar, and a candidate is kept only if the text holds a value with a unit, little
else, and the same value on two reads. The bar length in pixels divided by the value
in mm gives the scale.

    detect_scale_bar(img_bgr) -> ScaleBarDetection

The result carries the confidence ingredients (bar quality, OCR reliability); the
final scale-bar confidence is computed in
`extraits.process.confidence.scale_bar_confidence`, with every other confidence.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass

import cv2
import numpy as np

import easyocr


# --------------------------------------------------------------------------- #
# Unit handling
# --------------------------------------------------------------------------- #
UNIT_TO_MM: dict[str, float] = {
    "nm":     1e-6,
    "um":     0.001, "µm": 0.001, "μm": 0.001,
    "micron": 0.001, "microns": 0.001,
    "mm":     1.0,
    "cm":     10.0,
    "m":      1000.0,
}
OCR_LANGUAGES = ["en"]

# Cached EasyOCR reader (weights ~100 MB are downloaded on the first call),
# shared by every thread of the pipeline: the lock keeps two threads from each
# loading a copy on the first images.
_OCR_READER = None
_OCR_LOCK = threading.Lock()


def _ensure_ocr_reader():
    """Lazy-load and cache the EasyOCR reader, on the GPU when there is one."""
    global _OCR_READER
    with _OCR_LOCK:
        if _OCR_READER is None:
            import torch

            _OCR_READER = easyocr.Reader(OCR_LANGUAGES, gpu=torch.cuda.is_available(),
                                         verbose=False)
    return _OCR_READER


# --------------------------------------------------------------------------- #
# Parameters of the bar search (fractions refer to the side of the image the bar
# runs along, or across for the thickness)
# --------------------------------------------------------------------------- #
WORK_SIZE = 2400        # longest side of the image analysed (px)
MAX_THICKNESS = 0.025   # maximal bar thickness, fraction of the image side across it
MIN_LENGTH = 0.06       # minimal bar length, fraction of the image side along it
END_TOLERANCE = 3       # tolerance on the ends of a run from one row to the next (px)
MIN_CONTRAST = 40       # grey levels between a bar and its vertical neighbourhood
CANDIDATES_READ = 3     # number of best candidates whose label is read
MAX_EXTRA_CHARACTERS = 3  # letters/digits allowed in the label besides value and unit


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class BarCandidate:
    """A long, thin band of uniform colour, in full-resolution pixels."""
    orientation: str        # "horizontal" | "vertical"
    start: float            # first pixel along the bar
    end: float              # last pixel along the bar
    top: float              # first pixel across the bar
    bottom: float           # last pixel across the bar
    score: float            # contrast, uniformity, straightness and elongation
    dark: bool = True       # darker than its surroundings

    @property
    def length(self) -> float:
        return self.end - self.start

    @property
    def thickness(self) -> float:
        return self.bottom - self.top + 1

    @property
    def box(self) -> tuple[int, int, int, int]:
        """(x1, y1, x2, y2) in image coordinates."""
        a, b, c, d = (int(round(v)) for v in (self.start, self.top, self.end, self.bottom))
        return (a, b, c, d) if self.orientation == "horizontal" else (b, a, d, c)

    @property
    def quality(self) -> float:
        """Score mapped to [0, 1)."""
        return self.score / (1.0 + self.score)


@dataclass
class ScaleBarDetection:
    """Outcome of a scale-bar search on one image."""
    px_per_mm: float | None         # None if no bar with a readable label was found
    info: str                       # human-readable log line
    bar_quality: float | None       # quality of the retained bar, in [0, 1)
    ocr_reliability: float | None   # EasyOCR reliability of the label read
    bar_box: tuple[int, int, int, int] | None = None    # (x1, y1, x2, y2)
    text_box: tuple[int, int, int, int] | None = None   # area read by OCR (x1, y1, x2, y2)
    ocr_text: str | None = None                          # raw OCR read (joined fragments)


# --------------------------------------------------------------------------- #
# OCR text parsing
# --------------------------------------------------------------------------- #
# A value preceded by a comma or a point is the end of a decimal whose start was lost
# (',5 mm' read from '0,5 mm'): it is not taken.
_SCALE_PATTERN = re.compile(
    r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(nm|µm|μm|um|microns?|mm|cm|m)\b", re.IGNORECASE)
_UNIT_PATTERN = re.compile(r"(nm|µm|μm|um|microns?|mm|cm)\b", re.IGNORECASE)


def parse_scale_text(text: str) -> tuple[float, str] | None:
    """Extract a (value, unit) pair from raw OCR text.

    Handles formats like '500 µm', '1mm', '0.5 cm'. A read without a unit returns
    None: a bare number is most often a misread (another label, a fragment of the
    bar), and guessing its unit gives absurd scales (e.g. '3 3' read as 3 µm).
    """
    text = text.replace("μ", "µ")  # normalise Unicode mu variants
    m = _SCALE_PATTERN.search(text)
    if m:
        value_str = m.group(1).replace(",", ".")
        unit = m.group(2).lower().rstrip("s")   # 'microns' -> 'micron'
        return float(value_str), unit
    return None


def label_is_short(text: str) -> bool:
    """True if the text holds little besides the value and its unit.

    A scale-bar label reads '5 mm'; a long text with a length in it ('rectification
    targets 50mm x 20mm') belongs to something else.
    """
    text = text.replace("μ", "µ")
    m = _SCALE_PATTERN.search(text)
    if m is None:
        return False
    rest = text[:m.start()] + text[m.end():]
    return sum(ch.isalnum() for ch in rest) <= MAX_EXTRA_CHARACTERS


def _preprocess_for_ocr(crop_rgb: np.ndarray) -> np.ndarray:
    """Threshold a crop to help OCR on low-contrast labels. Returns RGB."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 8
    )
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)


def _ocr_reliability(raw_ocr) -> tuple[str, float]:
    """Join OCR fragments and estimate the reliability of the read.

    EasyOCR (detail=1) returns tuples (bbox, text, confidence). We prefer the
    fragments that actually contain a digit (those are the ones carrying the
    scale value) and average their confidence. If none contain a digit we fall
    back to the mean confidence of all fragments.
    """
    full_text = " ".join(r[1].strip() for r in raw_ocr)

    digit_confs = [float(r[2]) for r in raw_ocr if any(ch.isdigit() for ch in r[1])]
    all_confs = [float(r[2]) for r in raw_ocr]

    if digit_confs:
        reliability = float(np.mean(digit_confs))
    elif all_confs:
        reliability = float(np.mean(all_confs))
    else:
        reliability = 0.0
    return full_text, reliability


# --------------------------------------------------------------------------- #
# Bar search
# --------------------------------------------------------------------------- #
def _runs(row: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """(start, end) of the runs of True at least `min_len` pixels long."""
    d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = ends - starts >= min_len
    return list(zip(starts[keep].tolist(), ends[keep].tolist()))


def _horizontal_candidates(grey: np.ndarray) -> list[BarCandidate]:
    """Horizontal bars of a grey-level image, in its own pixels."""
    h, w = grey.shape
    k = max(3, int(MAX_THICKNESS * h) * 2 + 1)
    element = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k))
    groups = []
    for dark, op in ((True, cv2.MORPH_BLACKHAT), (False, cv2.MORPH_TOPHAT)):
        mask = cv2.morphologyEx(grey, op, element) > MIN_CONTRAST
        open_groups: dict[tuple[int, int], list] = {}   # last (start, end) -> group
        for y in range(h):
            following = {}
            for s, e in _runs(mask[y], int(MIN_LENGTH * w)):
                key = next((g for g in open_groups if abs(g[0] - s) <= END_TOLERANCE
                            and abs(g[1] - e) <= END_TOLERANCE), None)
                group = open_groups.pop(key) if key else [y, y, [], [], dark]
                group[1] = y
                group[2].append(s)
                group[3].append(e)
                following[(s, e)] = group
            groups.extend(open_groups.values())
            open_groups = following
        groups.extend(open_groups.values())

    candidates = []
    for y0, y1, starts, ends, dark in groups:
        thick = y1 - y0 + 1
        length = float(np.median(np.array(ends) - np.array(starts)))
        if thick < 2 or thick > 2 * MAX_THICKNESS * h or length < 4 * thick:
            continue
        if (y0 <= END_TOLERANCE or y1 >= h - 1 - END_TOLERANCE) and length > 0.5 * w:
            continue   # a line along the image edge, over half its side: the image frame
        x0, x1 = int(np.median(starts)), int(np.median(ends))
        band = grey[y0:y1 + 1, x0:x1].astype(float)
        above = grey[max(0, y0 - thick - 2):max(0, y0 - 2), x0:x1].astype(float)
        below = grey[y1 + 3:y1 + thick + 3, x0:x1].astype(float)
        sides = [s for s in (above, below) if s.size]   # one side only at an image edge
        if band.size == 0 or not sides:
            continue
        # Signed: a dark bar is darker than each side, a light bar lighter.
        sign = 1.0 if dark else -1.0
        contrast = min(sign * (s.mean() - band.mean()) for s in sides)
        if contrast <= 0:
            continue
        if not dark:
            # A light band as light as the area around it is the background left between
            # a dark bar and its label, not a bar.
            reach = int(max(6 * thick, 0.35 * length))
            area = grey[max(0, y0 - reach):y1 + reach + 1, x0:x1]
            if band.mean() - np.median(area) < MIN_CONTRAST:
                continue
        straightness = max(np.std(starts), np.std(ends))
        score = (contrast / (1.0 + band.std()) * min(1.0, length / (10.0 * thick))
                 / (1.0 + straightness))
        candidates.append(BarCandidate("horizontal", x0, x0 + length, y0, y1, score, dark))
    return candidates


def find_bar_candidates(img_bgr: np.ndarray) -> list[BarCandidate]:
    """Horizontal and vertical bar candidates, best first, in full-resolution pixels."""
    grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    h, w = grey.shape
    f = min(1.0, WORK_SIZE / max(h, w))
    if f < 1.0:
        grey = cv2.resize(grey, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    candidates = []
    for orientation, img in (("horizontal", grey), ("vertical", np.ascontiguousarray(grey.T))):
        for c in _horizontal_candidates(img):
            c.orientation = orientation
            c.start, c.end, c.top, c.bottom = (v / f for v in (c.start, c.end, c.top, c.bottom))
            candidates.append(c)
    return sorted(candidates, key=lambda c: -c.score)


# --------------------------------------------------------------------------- #
# Label reading
# --------------------------------------------------------------------------- #
def _label_area(c: BarCandidate, shape) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2) of the area around the bar where its label is looked for."""
    h, w = shape[:2]
    along = 0.1 * c.length
    across = max(6 * c.thickness, 0.35 * c.length)
    a0, a1 = c.start - along, c.end + along
    b0, b1 = c.top - across, c.bottom + across
    if c.orientation == "horizontal":
        x0, x1, y0, y1 = a0, a1, b0, b1
    else:
        x0, x1, y0, y1 = b0, b1, a0, a1
    return (int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1)))


def _read_label(reader, crop_rgb: np.ndarray, vertical: bool):
    """Read the label several times and keep the first value two reads agree on.

    The crop is upscaled when small; it is read as is, thresholded, enlarged, with a
    border, then halved (EasyOCR often drops a bold '1' in one of them). Reading stops
    when the first two reads find no unit. Returns (value_mm, text, reliability), or
    None when no two reads give the same value with a unit and a short label.
    """
    h, w = crop_rgb.shape[:2]
    f = min(max(1.0, 200 / min(h, w)), 1600 / max(h, w))
    if f != 1.0:
        crop_rgb = cv2.resize(crop_rgb, None, fx=f, fy=f,
                              interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
    kwargs = {"rotation_info": [90, 270]} if vertical else {}
    variants = (lambda: crop_rgb,
                lambda: _preprocess_for_ocr(crop_rgb),
                lambda: cv2.resize(crop_rgb, None, fx=1.5, fy=1.5,
                                   interpolation=cv2.INTER_CUBIC),
                lambda: cv2.copyMakeBorder(crop_rgb, 40, 40, 40, 40, cv2.BORDER_REPLICATE),
                lambda: cv2.resize(crop_rgb, None, fx=0.5, fy=0.5,
                                   interpolation=cv2.INTER_AREA))
    reads = []   # (value_mm, text, reliability) of the reads with a usable label
    unit_seen = False
    for i, variant in enumerate(variants):
        if i == 2 and not unit_seen:   # neither of the first two reads found a unit
            return None
        text, reliability = _ocr_reliability(
            reader.readtext(variant(), detail=1, paragraph=False, **kwargs))
        unit_seen = unit_seen or _UNIT_PATTERN.search(text) is not None
        parsed = parse_scale_text(text)
        if parsed is None or not label_is_short(text):
            continue
        value_mm = parsed[0] * UNIT_TO_MM.get(parsed[1], 1.0)
        if value_mm <= 0:
            continue
        for previous in reads:
            if abs(previous[0] - value_mm) <= 1e-9 * value_mm:
                return value_mm, text, (previous[2] + reliability) / 2
        reads.append((value_mm, text, reliability))
    return None


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def detect_scale_bar(img_bgr: np.ndarray) -> ScaleBarDetection:
    """Find the scale bar of an image and read its value.

    The best `CANDIDATES_READ` candidate bars are tried in turn; the first whose label
    is read (value with a unit, confirmed by a second read) gives the scale.
    """
    candidates = find_bar_candidates(img_bgr)
    if not candidates:
        return ScaleBarDetection(None, "No scale bar found.", None, None)
    reader = _ensure_ocr_reader()
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    for c in candidates[:CANDIDATES_READ]:
        area = _label_area(c, img_bgr.shape)
        x0, y0, x1, y1 = area
        crop = img_rgb[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        try:
            read = _read_label(reader, crop, c.orientation == "vertical")
        except Exception as exc:  # noqa: BLE001 - report any OCR failure in the log
            return ScaleBarDetection(None, f"OCR failed: {exc}", c.quality, 0.0,
                                     bar_box=c.box, text_box=area)
        if read is None:
            continue
        value_mm, text, reliability = read
        px_per_mm = c.length / value_mm
        info = (f"Scale bar: '{text}' ({c.length:.0f} px -> {value_mm:.4f} mm) "
                f"-> {px_per_mm:.2f} px/mm  [{c.orientation}, quality={c.quality:.3f}, "
                f"ocr={reliability:.3f}]")
        return ScaleBarDetection(px_per_mm, info, c.quality, reliability,
                                 bar_box=c.box, text_box=area, ocr_text=text)
    return ScaleBarDetection(None, "No bar with a readable label (value and unit).",
                             candidates[0].quality, 0.0)
