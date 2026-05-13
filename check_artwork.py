"""
Artwork Text Formatting Checker using Azure Document Intelligence.

Checks:
1. Text is printed in black on a white background.
2. Line spacing >= 120% of font size.
3. A single font family is used throughout.
4. No serif fonts.

Uses Document Intelligence's prebuilt-layout model with the styleFont add-on.
"""

import os
import sys
import json
import re
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from dotenv import load_dotenv
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest, DocumentAnalysisFeature

from azure_auth import get_di_credential


# ---------------------------------------------------------------------------
# Pixel-to-mm calibration from dimension arrows
# ---------------------------------------------------------------------------

def _longest_dark_run(arr, threshold: int = 150) -> int:
    """Return the length of the longest contiguous run of dark values in a 1-D array."""
    best = 0
    current = 0
    for val in arr:
        if val < threshold:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


def _longest_dark_run_pos(arr: np.ndarray, threshold: int = 150) -> tuple[int, int, int]:
    """Return (length, start_idx, end_idx) of the longest contiguous dark run."""
    mask = arr < threshold
    if not mask.any():
        return 0, 0, 0
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    lengths = ends - starts
    idx = int(np.argmax(lengths))
    return int(lengths[idx]), int(starts[idx]), int(ends[idx] - 1)


def _scan_vertical_arrow(image_path: str, x_in: float, dpi: int = 300,
                         search_radius_in: float = 0.4
                         ) -> tuple[int, int] | None:
    """Find the longest contiguous dark vertical run near a given x-coordinate.

    Used to locate a dimension arrow on the rendered page when only its
    label position is known. *x_in* is the x-coordinate (in inches) of
    the label's center; we scan a band of columns ±search_radius_in
    around it. Returns (y_start_px, y_end_px) of the longest dark run,
    or None if nothing usable is found.
    """
    img = Image.open(image_path)
    pixels = np.array(img)
    if pixels.ndim == 3:
        gray = np.mean(pixels[:, :, :3], axis=2)
    else:
        gray = pixels.astype(float)
    H, W = gray.shape
    x_px = int(x_in * dpi)
    radius = int(search_radius_in * dpi)
    x0 = max(0, x_px - radius)
    x1 = min(W, x_px + radius)
    step = max(1, (x1 - x0) // 80)
    best = (0, 0, 0)  # (length, y_start, y_end)
    for x in range(x0, x1, step):
        L, s, e = _longest_dark_run_pos(gray[:, x])
        if L > best[0]:
            best = (L, s, e)
    if best[0] < int(0.5 * dpi):  # require at least 0.5 inch
        return None
    return best[1], best[2]


def _scan_horizontal_arrow(image_path: str, y_in: float, dpi: int = 300,
                           search_radius_in: float = 0.4
                           ) -> tuple[int, int] | None:
    """Mirror of _scan_vertical_arrow for horizontal arrows."""
    img = Image.open(image_path)
    pixels = np.array(img)
    if pixels.ndim == 3:
        gray = np.mean(pixels[:, :, :3], axis=2)
    else:
        gray = pixels.astype(float)
    H, W = gray.shape
    y_px = int(y_in * dpi)
    radius = int(search_radius_in * dpi)
    y0 = max(0, y_px - radius)
    y1 = min(H, y_px + radius)
    step = max(1, (y1 - y0) // 80)
    best = (0, 0, 0)
    for y in range(y0, y1, step):
        L, s, e = _longest_dark_run_pos(gray[y, :])
        if L > best[0]:
            best = (L, s, e)
    if best[0] < int(0.5 * dpi):
        return None
    return best[1], best[2]


def detect_artwork_bbox_pixels(
    image_path: str,
    clp_region_px: tuple[float, float, float, float] | None = None,
) -> tuple[int, int, int, int] | None:
    """
    Detect the artwork rectangle by finding the dimension arrows in the
    page margins. Returns (x_min, y_min, x_max, y_max) in pixel coords,
    or None if no clear horizontal/vertical arrows are found.

    The horizontal arrow's endpoints give the artwork's left/right edges;
    the vertical arrow's endpoints give the top/bottom edges.

    If *clp_region_px* is given (x_min, y_min, x_max, y_max in pixels),
    only arrows that bracket that region are considered — this targets
    the BACK panel (which contains the CLP block) instead of any other
    panel on the same page (e.g. the front face).
    """
    img = Image.open(image_path)
    pixels = np.array(img)
    if pixels.ndim == 3:
        gray = np.mean(pixels[:, :, :3], axis=2)
    else:
        gray = pixels.astype(float)
    H, W = gray.shape

    # When we don't know where to look, require a long arrow to avoid
    # locking onto noise. When we DO know the CLP block, an arrow that
    # merely brackets the block is enough.
    if clp_region_px is not None:
        cx0, cy0, cx1, cy1 = clp_region_px
        min_h_span = max(50, int((cx1 - cx0) * 0.9))
        min_v_span = max(50, int((cy1 - cy0) * 0.9))
    else:
        min_h_span = min_v_span = max(400, int(min(H, W) * 0.30))

    # Sample rows / columns (full scan would be slow on 4000×4000 renders).
    row_step = max(1, H // 600)
    col_step = max(1, W // 600)

    if clp_region_px is not None:
        cx0, cy0, cx1, cy1 = clp_region_px
        # The arrow must enclose the CLP block (with a small slack) so
        # we lock onto the back panel's dimension arrows.
        slack_x = max(20, int((cx1 - cx0) * 0.05))
        slack_y = max(20, int((cy1 - cy0) * 0.05))

        def h_ok(s: int, e: int) -> bool:
            return s <= cx0 + slack_x and e >= cx1 - slack_x

        def v_ok(s: int, e: int) -> bool:
            return s <= cy0 + slack_y and e >= cy1 - slack_y
    else:
        def h_ok(s: int, e: int) -> bool:
            return True

        def v_ok(s: int, e: int) -> bool:
            return True

    # Pick the LONGEST dark run that brackets the CLP block (or the
    # longest overall when no CLP region is given). The dimension arrows
    # are the longest near-edge runs that span the panel.
    best_h = (0, 0, 0, 0)  # (length, x_start, x_end, y)
    for y in range(0, H, row_step):
        L, s, e = _longest_dark_run_pos(gray[y, :])
        if L > best_h[0] and h_ok(s, e):
            best_h = (L, s, e, y)

    if best_h[0] < min_h_span:
        return None

    # The vertical dimension arrow sits in the margin just outside the
    # panel (left or right of the horizontal arrow's endpoints). Scanning
    # only those margin bands avoids long page-border lines elsewhere.
    h_x0, h_x1 = best_h[1], best_h[2]
    margin = max(20, int((h_x1 - h_x0) * 0.15))
    left_band = range(max(0, h_x0 - margin), min(W, h_x0 + 5), col_step)
    right_band = range(max(0, h_x1 - 5), min(W, h_x1 + margin), col_step)

    best_v = (0, 0, 0, 0)  # (length, y_start, y_end, x)
    for x in list(left_band) + list(right_band):
        L, s, e = _longest_dark_run_pos(gray[:, x])
        if L > best_v[0] and v_ok(s, e):
            best_v = (L, s, e, x)

    if best_v[0] < min_v_span:
        return None

    # Horizontal arrow defines left/right; vertical arrow defines top/bottom.
    return (best_h[1], best_v[1], best_h[2], best_v[2])


def artwork_bbox_from_dimensions(
    rendered_path: str,
    region: tuple[float, float, float, float],
    detected_dims: list[dict],
    pages: list,
) -> tuple[int, int, int, int] | None:
    """Derive the back-panel pixel bbox from detected dimension arrows.

    Used when pixel-based arrow detection (``detect_artwork_bbox_pixels``)
    fails to bracket the CLP region. Strategy:
      1. Take the largest horizontal arrow value as panel WIDTH (mm) and
         the largest vertical arrow value as panel HEIGHT (mm).
      2. Locate the FRONT panel from the arrow LABEL positions.
      3. Mirror across the page's vertical centerline if the CLP block is
         on the opposite half — that is the back panel.
      4. Slide / clamp so the rectangle actually encloses the CLP block.

    Returns ``(x_min, y_min, x_max, y_max)`` in render pixels, or ``None``
    when no horizontal+vertical pair is available.
    """
    h_dims = [d for d in detected_dims if d["direction"] == "horizontal"]
    v_dims = [d for d in detected_dims if d["direction"] == "vertical"]
    max_h = max(h_dims, key=lambda d: d["value_mm"]) if h_dims else None
    max_v = max(v_dims, key=lambda d: d["value_mm"]) if v_dims else None

    if max_h and max_v:
        page = pages[0]
        page_w = getattr(page, "width", None)
        page_h = getattr(page, "height", None)
        panel_w_in = max_h["value_mm"] / 25.4
        panel_h_in = max_v["value_mm"] / 25.4

        front_cx = max_h["cx"]

        v_arrow = _scan_vertical_arrow(rendered_path, max_v["cx"])
        if v_arrow is not None:
            front_y0 = v_arrow[0] / _RENDER_DPI
            front_y1 = v_arrow[1] / _RENDER_DPI
        else:
            clp_cy = (region[1] + region[3]) / 2.0
            front_y0 = clp_cy - panel_h_in / 2.0
            front_y1 = front_y0 + panel_h_in
        front_x0 = front_cx - panel_w_in / 2.0
        front_x1 = front_x0 + panel_w_in

        clp_cx = (region[0] + region[2]) / 2.0
        front_panel_cx = (front_x0 + front_x1) / 2.0
        if page_w and ((clp_cx > page_w / 2.0) != (front_panel_cx > page_w / 2.0)):
            new_cx = page_w - front_panel_cx
            back_x0 = new_cx - panel_w_in / 2.0
            back_x1 = back_x0 + panel_w_in
            back_y0, back_y1 = front_y0, front_y1
        else:
            back_x0, back_y0 = front_x0, front_y0
            back_x1, back_y1 = front_x1, front_y1

        cx0_clp, cy0_clp, cx1_clp, cy1_clp = region
        if back_x0 > cx0_clp:
            back_x0 = cx0_clp
            back_x1 = back_x0 + panel_w_in
        if back_x1 < cx1_clp:
            back_x1 = cx1_clp
            back_x0 = back_x1 - panel_w_in
        if back_y0 > cy0_clp:
            back_y0 = cy0_clp
            back_y1 = back_y0 + panel_h_in
        if back_y1 < cy1_clp:
            back_y1 = cy1_clp
            back_y0 = back_y1 - panel_h_in

        if page_w:
            if back_x1 > page_w:
                back_x1 = page_w
                back_x0 = back_x1 - panel_w_in
            if back_x0 < 0:
                back_x0 = 0.0
                back_x1 = panel_w_in
        if page_h:
            if back_y1 > page_h:
                back_y1 = page_h
                back_y0 = back_y1 - panel_h_in
            if back_y0 < 0:
                back_y0 = 0.0
                back_y1 = panel_h_in

        return (
            int(back_x0 * _RENDER_DPI),
            int(back_y0 * _RENDER_DPI),
            int(back_x1 * _RENDER_DPI),
            int(back_y1 * _RENDER_DPI),
        )

    # Last resort: union CLP block + dimension annotation bboxes.
    xs = [region[0], region[2]]
    ys = [region[1], region[3]]
    for d in detected_dims:
        b = d.get("bbox")
        if not b:
            continue
        xs.extend([b["x_min"], b["x_max"]])
        ys.extend([b["y_min"], b["y_max"]])
    x0, y0 = min(xs), min(ys)
    x1, y1 = max(xs), max(ys)
    return (
        int(x0 * _RENDER_DPI),
        int(y0 * _RENDER_DPI),
        int(x1 * _RENDER_DPI),
        int(y1 * _RENDER_DPI),
    )


def calibrate_from_arrows(image_path: str,
                          h_mm: float = 160, v_mm: float = 230) -> float:
    """
    Detect dimension arrows in the artwork margin and return px/mm scale.

    Scans the top rows for a horizontal arrow and the left columns for
    a vertical arrow.  *h_mm* / *v_mm* are the known physical sizes the
    arrows represent (default 160 mm / 230 mm).
    """
    img = Image.open(image_path)
    pixels = np.array(img)
    gray = np.mean(pixels[:, :, :3], axis=2)

    scan_margin = 50          # rows / columns near the edge to scan
    min_span_frac = 0.20      # arrow must span >= 20% of image dimension

    scales = []

    # ---- Horizontal arrow: scan top rows ----
    min_h = max(400, int(gray.shape[1] * min_span_frac))
    best_h_span = 0
    for y in range(min(scan_margin, gray.shape[0])):
        span = _longest_dark_run(gray[y, :])
        if span > best_h_span:
            best_h_span = span
    if best_h_span > min_h:
        scales.append((f"{h_mm}mm (horizontal)", best_h_span, h_mm))

    # ---- Vertical arrow: scan left columns ----
    min_v = max(400, int(gray.shape[0] * min_span_frac))
    best_v_span = 0
    for x in range(min(scan_margin, gray.shape[1])):
        span = _longest_dark_run(gray[:, x])
        if span > best_v_span:
            best_v_span = span
    if best_v_span > min_v:
        scales.append((f"{v_mm}mm (vertical)", best_v_span, v_mm))

    if not scales:
        return 0.0

    avg_scale = sum(px / mm for _, px, mm in scales) / len(scales)
    return avg_scale


# ---------------------------------------------------------------------------
# Scanned-PDF helpers
# ---------------------------------------------------------------------------

_RENDER_DPI = 300


def _is_scanned_pdf(pdf_path: str) -> bool:
    """Return True if the PDF is image-based (scanned) with no native text layer."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return False
    doc = fitz.open(pdf_path)
    page = doc[0]
    native_text = page.get_text("text").strip()
    images = page.get_images(full=True)
    doc.close()
    # Scanned PDFs have full-page images but almost no embedded text.
    return bool(images) and len(native_text) < 100


def _render_pdf_page(pdf_path: str, dpi: int = _RENDER_DPI) -> str:
    """Render the first page of a PDF to a temporary PNG and return its path."""
    import fitz  # PyMuPDF
    doc = fitz.open(pdf_path)
    page = doc[0]
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat)
    fd, tmp_path = tempfile.mkstemp(suffix=".png")
    os.close(fd)  # close so PyMuPDF can write on Windows
    pix.save(tmp_path)
    doc.close()
    return tmp_path


# ---------------------------------------------------------------------------
# Dimension extraction from OCR text
# ---------------------------------------------------------------------------

# Matches: "160 mm", "230 mm", "89. mm", "195. mm",
# "133,1 mm", "133.1 mm". Decimal separator may be "." or ",".
_DIM_WITH_UNIT_RE = re.compile(r'^(\d+)(?:[.,](\d+))?\s*\.?\s*mm$', re.IGNORECASE)
_DIM_EUROPEAN_RE = re.compile(r'^(\d+),(\d+)$')


def extract_dimensions(pages: list, clp_region=None) -> list[dict]:
    """
    Find dimension annotations in OCR lines.

    Proof sheets typically have dimension arrows with text like
    "160 mm", "195. mm", or European-decimal "138,7" (meaning 138.7 mm).
    Returns a list of dicts with value_mm, direction, text, and position.

    If *clp_region* is provided (x_min, y_min, x_max, y_max),
    only dimensions on the same side of the page as the CLP block
    (i.e. the backside of the product) are returned.
    """
    dimensions = []
    for page in pages:
        for line in (page.lines or []):
            text = line.content.strip()
            value_mm = None

            # Pattern 1: number + "mm" suffix (e.g. "160 mm", "89. mm",
            # "133,1 mm", "133.1 mm")
            m = _DIM_WITH_UNIT_RE.match(text)
            if m:
                if m.group(2):
                    value_mm = float(f"{m.group(1)}.{m.group(2)}")
                else:
                    value_mm = float(m.group(1))

            # Pattern 2: European decimal without unit (e.g. "138,7")
            if value_mm is None:
                m = _DIM_EUROPEAN_RE.match(text)
                if m:
                    value_mm = float(f"{m.group(1)}.{m.group(2)}")

            if value_mm is None or value_mm < 50:
                continue

            poly = line.polygon
            if not poly or len(poly) < 8:
                continue

            # Classify direction from bounding box aspect ratio
            xs = [poly[i] for i in (0, 2, 4, 6)]
            ys = [poly[i] for i in (1, 3, 5, 7)]
            bbox_w = max(xs) - min(xs)
            bbox_h = max(ys) - min(ys)
            direction = "vertical" if bbox_h > bbox_w * 1.5 else "horizontal"

            # Centre position for grouping
            cx = (min(xs) + max(xs)) / 2.0
            cy = (min(ys) + max(ys)) / 2.0

            dimensions.append({
                "value_mm": value_mm,
                "direction": direction,
                "text": text,
                "cx": round(cx, 2),
                "cy": round(cy, 2),
                "bbox": _polygon_bbox(poly),
            })

    # ---- Filter to backside (CLP side) dimensions only ----
    if clp_region and dimensions and pages:
        page = pages[0]
        page_w = page.width
        clp_cx = (clp_region[0] + clp_region[2]) / 2.0
        # Determine which half of the page the CLP block is on
        clp_on_right = clp_cx > page_w / 2.0
        if clp_on_right:
            dimensions = [d for d in dimensions if d["cx"] > page_w / 2.0]
        else:
            dimensions = [d for d in dimensions if d["cx"] < page_w / 2.0]

    return dimensions


# ---------------------------------------------------------------------------
# Region-of-interest: find the CLP/GHS regulatory text block
# ---------------------------------------------------------------------------

# CLP signal words (multilingual, accent-insensitive)
_CLP_SIGNAL_WORDS = re.compile(
    r'\b(danger|warning|'
    r'varován[ií]|pozor|nebezpe[čc][íi]|'        # Czech
    r'varovanie|nebezpe[čc]enstvo|'              # Slovak
    r'achtung|gefahr|'                           # German
    r'avertissement|'                            # French
    r'atenci[óo]n|peligro|'                      # Spanish
    r'aten[çc][ãa]o|perigo|'                     # Portuguese
    r'attenzione|pericolo|'                      # Italian
    r'uwaga|niebezpiecze[nń]stwo|'               # Polish
    r'vesz[éerr]ly|figyelem|'                    # Hungarian
    r'waarschuwing|gevaar)\b',                   # Dutch
    re.IGNORECASE,
)

# Content markers that appear AFTER the CLP block (composition, dosage, etc.)
_POST_CLP_MARKERS = re.compile(
    r'(\b(obsah|zlo[žz]enie|slo[žz]en[ií]|ingredients?|composition|'
    r'inhaltsstoff\w*|sastojci|sastojaka|sestavine|sastav|sk[lł]adniki|'
    r'ingr[eé]dient\w*|ingredient[ei]\w*|ingredient[oa]s|'
    r'[öo]sszetev[oő]k|samenstelling|'
    r'd[áa]vkov[áa]n[ií]|dosage|dosering|dosaggio|dosificaci[óo]n|'
    r'contiene entre otros ingredientes|'
    r'composici[óo]n|zusammensetzung|'
    r'contains among other|'
    r'tensioactivos)\b|\(inci\))',
    re.IGNORECASE,
)

# End-of-CLP markers: the CLP block typically ends with a contact phone
# number or a manufacturer / locale website. Match common shapes:
#   - URLs:   www.henkel.si, http(s)://..., henkel.de
#   - Phones: +43 1 ..., 0800 ..., 00 800 ..., (01) 711..., tel: ...
_CLP_END_MARKERS = re.compile(
    r'(www\.[a-z0-9\-]+\.[a-z]{2,}|'
    r'https?://|'
    r'\btel\.?\s*[:.]?\s*[+\d]|'
    r'\+\s*\d[\d\s\-/().]{6,}|'
    r'\b00\s*\d{2,3}[\s\-/]\d|'
    r'\b0\d{2,4}[\s\-/]\d{3,}|'
    r'\b\d{3,4}[\s\-/]\d{3,}[\s\-/]\d{2,})',
    re.IGNORECASE,
)

# Language prefix at the start of a line. Matches both the colon style
# ("CZ:", "AT:", "DE:") and the dash style ("CZ – Přípravek …",
# "PL - Płyn …"). The dash may be hyphen, en-dash or em-dash.
_LANG_PREFIX = re.compile(r'^\s*[A-Z]{2}\s*[:\-–—]')


def find_clp_block(pages: list):
    """
    Locate the CLP/GHS regulatory safety text block on the label.

    Returns ``(bbox, corners)`` where ``bbox`` is the axis-aligned
    ``(x_min, y_min, x_max, y_max)`` in the page's native unit and
    ``corners`` is a list of 4 ``(x, y)`` points in reading order
    (TL, TR, BR, BL) for the *rotated* rectangle aligned with the text.
    Returns ``(None, None)`` when no CLP block is found.

    The CLP block is the complete regulatory safety section required under
    CLP/GHS regulations, including all languages as printed. It includes:
      - Signal word (Danger / Warning equivalents in any language)
      - Hazard statements (H-phrases)
      - Precautionary statements (P-phrases)
      - Supplemental EUH statements
      - First aid instructions / Emergency instructions
      - Poison centre / emergency contact details and phone numbers
      - Toxicology or medical advice text

    It does NOT include product descriptions, marketing text, composition
    lists, dosage tables, or manufacturer/design metadata.

    Strategy:
      1. Find the "!" GHS hazard pictogram as area anchor.
      2. Establish a local reading frame from the anchor's polygon
         (handles 0\u00b0 / 90\u00b0 / 180\u00b0 / 270\u00b0 rotated text).
      3. Collect candidate lines in the local "column" around the anchor.
      4. Extend a contiguous block in both directions in the local frame.
      5. Snap the top to the GHS pictogram's top edge.
      6. Trim the bottom before the first composition/ingredients marker.
      7. Compute a tight bbox in the local frame and project the 4
         corners back to page coordinates.
    """

    for page in pages:
        lines = page.lines or []

        # Adapt thresholds to the page's coordinate system.
        # DI returns pixels for images and inches for PDFs.
        page_unit = getattr(page, "unit", None) or "pixel"
        if page_unit == "inch":
            gap_threshold = 0.25   # inches
            col_left = 1.0         # inches – max left offset from anchor
            col_right = 3.5        # inches – max right offset from anchor (text column width)
            col_perp = 5.0         # inches – max perpendicular offset (block height)
        else:
            gap_threshold = 30     # pixels
            col_left = 100         # pixels
            col_right = 350        # pixels
            col_perp = 500         # pixels

        # ---- Step 1: Find the "!" GHS hazard pictogram ----
        bang_x = bang_y_top = bang_y_bot = None
        bang_polygon = None
        for line in lines:
            if line.content.strip() == "!" and line.polygon and len(line.polygon) >= 8:
                p = line.polygon
                bang_x = p[0]
                bang_y_top = min(p[1], p[3])
                bang_y_bot = max(p[5], p[7])
                bang_polygon = p
                break

        # Fallback: use first line containing a CLP signal word
        if bang_x is None:
            for line in lines:
                if _CLP_SIGNAL_WORDS.search(line.content):
                    p = line.polygon
                    if p and len(p) >= 8:
                        bang_x = p[0]
                        bang_y_top = min(p[1], p[3])
                        bang_y_bot = max(p[5], p[7])
                        bang_polygon = p
                        break

        if bang_x is None:
            continue

        # ---- Compute local axes from the anchor's polygon -----------------
        # Azure DI polygons go (top-left, top-right, bottom-right, bottom-left)
        # in *reading* order. The vector TL→TR is the reading direction;
        # TL→BL is the line-stacking direction (perpendicular to reading).
        # For upright text these are (1,0) and (0,1); for sideways text
        # they rotate accordingly.
        ax_read, ay_read = (
            bang_polygon[2] - bang_polygon[0],
            bang_polygon[3] - bang_polygon[1],
        )
        ax_down, ay_down = (
            bang_polygon[6] - bang_polygon[0],
            bang_polygon[7] - bang_polygon[1],
        )
        rl = math.hypot(ax_read, ay_read) or 1.0
        dl = math.hypot(ax_down, ay_down) or 1.0
        ux_r, uy_r = ax_read / rl, ay_read / rl   # unit reading vector
        ux_d, uy_d = ax_down / dl, ay_down / dl   # unit down vector
        bang_anchor_x = (bang_polygon[0] + bang_polygon[4]) / 2
        bang_anchor_y = (bang_polygon[1] + bang_polygon[5]) / 2

        def to_local(px: float, py: float) -> tuple[float, float]:
            """Project page-coords onto (reading, down) axes from the anchor."""
            dx = px - bang_anchor_x
            dy = py - bang_anchor_y
            return dx * ux_r + dy * uy_r, dx * ux_d + dy * uy_d

        # ---- Step 2: Collect candidate lines in the same (local) column --
        candidates = []
        for ln in lines:
            p = ln.polygon
            if not p or len(p) < 8:
                continue
            text = ln.content.strip()
            if text == "!":
                continue
            # Skip dimension annotations.
            if _DIMENSION_ANNOTATION_RE.match(text) or _DIM_EUROPEAN_RE.match(text):
                continue

            # Project the line's top-left and bottom-right onto local axes.
            tl_r, tl_d = to_local(p[0], p[1])
            br_r, br_d = to_local(p[4], p[5])
            l_r_min, l_r_max = min(tl_r, br_r), max(tl_r, br_r)
            l_d_min, l_d_max = min(tl_d, br_d), max(tl_d, br_d)

            # Same-column test in local axes: line must overlap the
            # anchor's reading-direction span (with slack).
            if l_r_max < -col_left or l_r_min > col_right:
                continue
            # And not be too far perpendicular (column width).
            if l_d_min > col_perp or l_d_max < -col_perp:
                continue

            candidates.append((l_d_min, l_d_max, p, ln.content))

        if not candidates:
            return None, None

        candidates.sort(key=lambda c: c[0])

        # ---- Refine rotation by averaging across all candidate lines ----
        # A single polygon (the "!" glyph or one text line) is too small
        # to give a reliable angle. Compute a length-weighted mean
        # reading direction from every candidate line, then re-project.
        sx = sy = 0.0
        for _, _, p, _ in candidates:
            vx = p[2] - p[0]
            vy = p[3] - p[1]
            length = math.hypot(vx, vy)
            if length > 0:
                # Weight by length so long lines dominate.
                sx += vx
                sy += vy
        norm = math.hypot(sx, sy)
        if norm > 0:
            ux_r, uy_r = sx / norm, sy / norm
            # Packaging text is virtually always rotated by exactly
            # 0°, 90°, 180° or 270° relative to the page. Snap to the
            # nearest cardinal direction to remove sub-degree jitter
            # from OCR polygon noise.
            cardinals = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
            ux_r, uy_r = max(cardinals, key=lambda v: ux_r * v[0] + uy_r * v[1])
            # Down axis = reading axis rotated 90° clockwise in screen
            # coords (y grows downward).
            ux_d, uy_d = -uy_r, ux_r
            # Re-project all candidates with the refined axes.
            new_cands = []
            for _, _, p, txt in candidates:
                tl_r, tl_d = to_local(p[0], p[1])
                br_r, br_d = to_local(p[4], p[5])
                d_min = min(tl_d, br_d)
                d_max = max(tl_d, br_d)
                new_cands.append((d_min, d_max, p, txt))
            new_cands.sort(key=lambda c: c[0])
            candidates = new_cands

        # ---- Step 3: Find closest candidate to anchor (local 'down' axis) -
        anchor_idx = min(
            range(len(candidates)),
            key=lambda i: abs((candidates[i][0] + candidates[i][1]) / 2),
        )

        # ---- Step 4: Extend contiguous block in both directions ----
        top_idx = anchor_idx
        for i in range(anchor_idx - 1, -1, -1):
            gap = candidates[i + 1][0] - candidates[i][1]
            if gap > gap_threshold:
                break
            top_idx = i

        bot_idx = anchor_idx
        for i in range(anchor_idx + 1, len(candidates)):
            gap = candidates[i][0] - candidates[i - 1][1]
            if gap > gap_threshold:
                break
            bot_idx = i

        # ---- Step 5: Anchor top near the GHS pictogram, but include any
        # CLP-style header line(s) that sit ON or just ABOVE the pictogram
        # row. CLP blocks commonly start with a language prefix
        # ("AT:", "DE:", "SI:", ...) printed alongside the first hazard
        # word ("Waschmittel", "Achtung", "Gefahr", ...). We expand the
        # top whenever the previous candidate either overlaps the
        # pictogram row vertically or is a language-prefix / signal-word
        # line within ~2 pictogram-heights above it. ----
        bang_d_vals = [to_local(bang_polygon[i], bang_polygon[i + 1])[1]
                       for i in (0, 2, 4, 6)]
        bang_d_min = min(bang_d_vals)
        bang_d_max = max(bang_d_vals)
        bang_d_height = max(bang_d_max - bang_d_min, 1e-6)

        # Find earliest candidate whose vertical span reaches at-or-below
        # the pictogram top.
        new_top = next(
            (i for i, c in enumerate(candidates) if c[1] >= bang_d_min),
            None,
        )
        if new_top is not None:
            top_idx = max(top_idx, new_top)

        # Walk back through near-by header / signal-word lines, AND look
        # further up for a language-prefix line ("CZ \u2013 ...", "AT: ...")
        # that opens the CLP block — its first locale typically sits a
        # few lines above the pictogram. We keep walking back as long as
        # gaps between consecutive lines stay small (no large block break).
        small_gap = bang_d_height * 1.2
        while top_idx > 0:
            prev_d_min, prev_d_max, _, prev_text = candidates[top_idx - 1]
            cur_d_min = candidates[top_idx][0]
            gap = cur_d_min - prev_d_max

            overlaps = prev_d_max >= bang_d_min - bang_d_height * 0.25
            is_header = bool(_LANG_PREFIX.match(prev_text))
            is_signal = bool(_CLP_SIGNAL_WORDS.search(prev_text))

            if overlaps:
                top_idx -= 1
                continue
            # Pull in a header / signal line whenever the gap is small.
            if (is_header or is_signal) and gap < small_gap:
                top_idx -= 1
                continue
            # Pull in any line above as long as it sits in the CLP column
            # AND the gap to the next line stays small AND there is still
            # an unseen header line not too far above (search ahead up
            # to 6 lines).
            if gap < small_gap:
                ahead_has_header = any(
                    _LANG_PREFIX.match(candidates[k][3]) or
                    _CLP_SIGNAL_WORDS.search(candidates[k][3])
                    for k in range(max(0, top_idx - 7), top_idx)
                )
                if ahead_has_header:
                    top_idx -= 1
                    continue
            break

        # ---- Step 6: Trim the bottom of the CLP block.
        # (a) cap just BEFORE the first composition/ingredients marker;
        # (b) within that range, snap to the LAST phone/website line. ----
        for i in range(top_idx, bot_idx + 1):
            if _POST_CLP_MARKERS.search(candidates[i][3]):
                bot_idx = max(top_idx, i - 1)
                break

        last_end = None
        for i in range(top_idx, bot_idx + 1):
            if _CLP_END_MARKERS.search(candidates[i][3]):
                last_end = i
        if last_end is not None:
            bot_idx = last_end
            # The phone/website is typically followed by 1–2 trailing
            # address lines (e.g. "Republica Moldova."). Extend
            # forward through small-gap, ingredients-free lines.
            extra = 0
            j = bot_idx + 1
            while j < len(candidates) and extra < 2:
                if _POST_CLP_MARKERS.search(candidates[j][3]):
                    break
                gap = candidates[j][0] - candidates[j - 1][1]
                if gap > gap_threshold:
                    break
                bot_idx = j
                extra += 1
                j += 1

        # ---- Step 7: Compute tight bbox in the LOCAL frame, then project
        # the 4 corners back to page coords as a rotated rectangle. ----
        block_polys = [c[2] for c in candidates[top_idx:bot_idx + 1]]
        block_polys.append(bang_polygon)

        local_pts = []
        for poly in block_polys:
            for i in (0, 2, 4, 6):
                local_pts.append(to_local(poly[i], poly[i + 1]))
        r_min = min(p[0] for p in local_pts)
        r_max = max(p[0] for p in local_pts)
        d_min = min(p[1] for p in local_pts)
        d_max = max(p[1] for p in local_pts)

        # Pad the TOP and SIDES (around the pictogram) just enough for
        # the GHS diamond border – the polygon covers only the "!" glyph.
        # Do NOT pad the bottom: the last CLP line (phone/website) is
        # already the true end of the block.
        pad = bang_d_height * 0.15
        r_min -= pad
        r_max += pad
        d_min -= pad

        # Local→page transform: page = anchor + r * (ux_r, uy_r) + d * (ux_d, uy_d)
        def to_page(r: float, d: float) -> tuple[float, float]:
            return (
                bang_anchor_x + r * ux_r + d * ux_d,
                bang_anchor_y + r * uy_r + d * uy_d,
            )

        # Reading order: TL, TR, BR, BL.
        corners = [
            to_page(r_min, d_min),
            to_page(r_max, d_min),
            to_page(r_max, d_max),
            to_page(r_min, d_max),
        ]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        return bbox, corners
    return None, None


def line_in_region(polygon: list[float], region: tuple) -> bool:
    """Return True if the line's centre falls inside the region box."""
    x_min, y_min, x_max, y_max = region
    cx = (polygon[0] + polygon[2] + polygon[4] + polygon[6]) / 4
    cy = (polygon[1] + polygon[3] + polygon[5] + polygon[7]) / 4
    return x_min <= cx <= x_max and y_min <= cy <= y_max


def span_in_region(span, content: str, lines: list, region: tuple) -> bool:
    """Deprecated: text-based matching is ambiguous when the same short
    string appears in lines both inside and outside the region. Kept only
    for backward compatibility; new code should use
    :func:`_in_region_offset_ranges` + :func:`_span_overlaps_ranges`.
    """
    return _span_overlaps_ranges(span, _in_region_offset_ranges(lines, region))


def _in_region_offset_ranges(lines, region):
    """Return a sorted list of ``(start, end)`` content offsets covered by
    lines whose polygon centre falls inside *region*.

    Azure DI exposes ``line.spans`` (a list of
    :class:`DocumentSpan(offset, length)`) describing exactly which slice
    of ``result.content`` each line covers, so we can filter style-spans
    by offset without ambiguous text matching.
    """
    if region is None or not lines:
        return []
    ranges = []
    for line in lines:
        p = getattr(line, "polygon", None)
        if not p or len(p) < 8 or not line_in_region(p, region):
            continue
        for s in (getattr(line, "spans", None) or []):
            length = getattr(s, "length", 0) or 0
            if length <= 0:
                continue
            offset = getattr(s, "offset", 0) or 0
            ranges.append((offset, offset + length))
    ranges.sort()
    # Merge adjacent / overlapping ranges for faster lookup.
    merged = []
    for r0, r1 in ranges:
        if merged and r0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], r1))
        else:
            merged.append((r0, r1))
    return merged


def _span_overlaps_ranges(span, ranges) -> bool:
    """Return True if the style ``span`` overlaps any of ``ranges``."""
    if not ranges:
        return False
    s0 = getattr(span, "offset", 0) or 0
    s1 = s0 + (getattr(span, "length", 0) or 0)
    if s1 <= s0:
        return False
    for r0, r1 in ranges:
        if r1 <= s0:
            continue
        if r0 >= s1:
            break
        return True
    return False


def _find_line_for_offset(offset: int, lines):
    """Return ``(polygon, line_text)`` for the line containing *offset*."""
    for line in (lines or []):
        for s in (getattr(line, "spans", None) or []):
            o = getattr(s, "offset", 0) or 0
            length = getattr(s, "length", 0) or 0
            if o <= offset < o + length:
                return getattr(line, "polygon", None), getattr(line, "content", "")
    return None, None


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def hex_to_rgb(hex_color: str) -> tuple[int, int, int] | None:
    """Convert '#RRGGBB' to (R, G, B). Returns None if not a valid hex color."""
    hex_color = hex_color.lstrip("#")
    if len(hex_color) != 6 or not all(c in '0123456789abcdefABCDEF' for c in hex_color):
        return None
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def is_near_black(hex_color: str, threshold: int = 60) -> bool:
    """Return True if the colour is close to black."""
    rgb = hex_to_rgb(hex_color)
    if rgb is None:
        return False
    r, g, b = rgb
    return r <= threshold and g <= threshold and b <= threshold


def is_near_white(hex_color: str, threshold: int = 200) -> bool:
    """Return True if the colour is close to white."""
    rgb = hex_to_rgb(hex_color)
    if rgb is None:
        return True  # Unknown color, don't flag as background violation
    r, g, b = rgb
    return r >= threshold and g >= threshold and b >= threshold


def color_name(hex_color: str) -> str:
    """Return a human-friendly label for a hex colour."""
    if is_near_black(hex_color):
        return f"black ({hex_color})"
    if is_near_white(hex_color):
        return f"white ({hex_color})"
    return hex_color


# ---------------------------------------------------------------------------
# Check 1 – Black text on white background
# ---------------------------------------------------------------------------

def _find_span_line(span, content: str, lines: list, region: tuple = None):
    """Find the line that contains a span and return (polygon, line_text)."""
    span_text = content[span.offset: span.offset + span.length]
    for line in (lines or []):
        p = line.polygon
        if not p or len(p) < 8:
            continue
        if region and not line_in_region(p, region):
            continue
        if span_text in line.content:
            return p, line.content
    return None, None


def _polygon_bbox(poly) -> dict | None:
    """Convert an 8-value polygon to a compact bounding box dict."""
    if not poly or len(poly) < 8:
        return None
    xs = [poly[i] for i in (0, 2, 4, 6)]
    ys = [poly[i] for i in (1, 3, 5, 7)]
    return {
        "x_min": round(min(xs), 3),
        "y_min": round(min(ys), 3),
        "x_max": round(max(xs), 3),
        "y_max": round(max(ys), 3),
    }


def check_text_colors(styles: list, content: str,
                      lines: list = None, region: tuple = None) -> list[dict]:
    """Identify text spans whose colour or background violates the rule."""
    violations = []
    region_ranges = _in_region_offset_ranges(lines, region) if region else None

    for style in styles:
        color = getattr(style, "color", None)
        bg_color = getattr(style, "background_color", None)

        if color is None and bg_color is None:
            continue

        spans = style.spans or []
        for span in spans:
            # If a region filter is active, skip spans outside it.
            # Match by content offset (not text) to avoid leaking
            # short/duplicated strings from outside the region.
            if region_ranges is not None and not _span_overlaps_ranges(span, region_ranges):
                continue

            text_snippet = content[span.offset: span.offset + span.length][:80]
            poly, _line_txt = _find_line_for_offset(span.offset, lines)
            bbox = _polygon_bbox(poly)

            if color and not is_near_black(color):
                v = {
                    "type": "text_color",
                    "expected": "black",
                    "actual": color_name(color),
                    "text": text_snippet,
                }
                if bbox:
                    v["bbox"] = bbox
                violations.append(v)

            if bg_color and not is_near_white(bg_color):
                v = {
                    "type": "background_color",
                    "expected": "white",
                    "actual": color_name(bg_color),
                    "text": text_snippet,
                }
                if bbox:
                    v["bbox"] = bbox
                violations.append(v)

    return violations


# ---------------------------------------------------------------------------
# Check 2 – Line spacing >= 120 % of font size
# ---------------------------------------------------------------------------

def polygon_height(polygon: list[float]) -> float:
    """
    Estimate line height from the 8-value polygon
    [x0,y0, x1,y1, x2,y2, x3,y3] (top-left, top-right, bot-right, bot-left).
    Height = average of left-side and right-side vertical spans.
    """
    # y0=top-left-y, y3=bot-left-y, y1=top-right-y, y2=bot-right-y
    left_h = abs(polygon[7] - polygon[1])
    right_h = abs(polygon[5] - polygon[3])
    return (left_h + right_h) / 2.0


def polygon_top_y(polygon: list[float]) -> float:
    """Return the average top-edge Y of the bounding polygon."""
    return (polygon[1] + polygon[3]) / 2.0


# Typical descender ratio: descenders occupy ~20% of the total bounding-box
# height, so the baseline sits at ~80% from the top.  This is used to
# estimate baseline-to-baseline distance from DI's bounding polygons.
DESCENDER_RATIO = 0.20


def polygon_baseline_y(polygon: list[float]) -> float:
    """Estimate the baseline Y position of a line from its bounding polygon.

    The baseline is the line on which most letters sit.  Descenders
    (g, p, y, etc.) extend below it.  We approximate the baseline as
    ``top_y + height * (1 - DESCENDER_RATIO)``.
    """
    top_y = polygon_top_y(polygon)
    height = polygon_height(polygon)
    return top_y + height * (1 - DESCENDER_RATIO)


# Regex to detect proof-sheet dimension annotations like "195. mm", "160 mm"
_DIMENSION_ANNOTATION_RE = re.compile(r'^\d+(?:[.,]\d+)?\.?\s*mm$', re.IGNORECASE)

# CLP Annex I §1.2.1.4 minimum cap-height (mm) by container nominal capacity.
# We default to the strictest bracket (≤ 3 L) because the script does not
# know the pack volume. Override CLP_MIN_CAP_HEIGHT_MM at call site for
# larger packs:
#   ≤ 3 L         -> 1.2 mm
#   3  – 50 L     -> 1.8 mm
#   50 – 500 L    -> 2.4 mm
#   > 500 L       -> 3.0 mm
CLP_MIN_CAP_HEIGHT_MM = 1.2

# Characters whose presence in a word means the polygon includes a
# descender (or low-hanging punctuation), so the polygon height is NOT a
# good cap-height proxy. Words containing any of these are excluded from
# cap-height estimation.
_DESCENDER_CHARS = set("gjpqyGJQY,;()[]{}_")


def _word_cap_height(word) -> float | None:
    """Return polygon height of *word* if it has no descenders, else None."""
    poly = getattr(word, "polygon", None)
    content = getattr(word, "content", "") or ""
    if not poly or len(poly) < 8 or not content:
        return None
    if any(ch in _DESCENDER_CHARS for ch in content):
        return None
    h = polygon_height(poly)
    return h if h > 0 else None


def _line_cap_height(line) -> float:
    """Estimate a line's cap/x-height from its descender-free word polygons.

    Uses the median height of qualifying words (more robust than the
    mean against OCR polygon noise). Falls back to a descender-corrected
    line-polygon height when DI returns no usable words.
    """
    words = getattr(line, "words", None) or []
    heights = [h for h in (_word_cap_height(w) for w in words) if h]
    if heights:
        heights.sort()
        return heights[len(heights) // 2]
    poly = getattr(line, "polygon", None)
    if not poly:
        return 0.0
    return polygon_height(poly) * (1 - DESCENDER_RATIO)


def _group_paragraphs(line_metrics: list) -> list[list]:
    """Group consecutive (sorted) lines into logical paragraphs.

    Splits a paragraph when:
      - baseline-to-baseline gap > 2.5 × prior cap-height (block break);
      - cap-height changes by > 25 % (header → body, language switch);
      - the next line opens with a CLP language prefix ("DE:", "AT –", …).
    """
    if not line_metrics:
        return []
    paragraphs = [[line_metrics[0]]]
    for prev, curr in zip(line_metrics, line_metrics[1:]):
        _, _, prev_cap, _, prev_poly = prev
        _, _, curr_cap, curr_text, curr_poly = curr

        prev_bl = polygon_baseline_y(prev_poly)
        curr_bl = polygon_baseline_y(curr_poly)
        bl_gap = curr_bl - prev_bl

        ref_cap = max(prev_cap, 1e-6)
        big_gap = bl_gap > 2.5 * ref_cap
        size_jump = (max(prev_cap, curr_cap)
                     / max(min(prev_cap, curr_cap), 1e-6)) > 1.25
        is_lang = bool(_LANG_PREFIX.match(curr_text))

        if big_gap or size_jump or is_lang:
            paragraphs.append([curr])
        else:
            paragraphs[-1].append(curr)
    return paragraphs


def check_line_spacing(pages: list, region: tuple = None,
                       px_per_mm: float = 0.0,
                       units: str = 'pixels',
                       mm_per_inch: float = 25.4,
                       min_cap_height_mm: float = CLP_MIN_CAP_HEIGHT_MM
                       ) -> list[dict]:
    """
    Per-paragraph CLP legibility check:

      a) `tight_leading` — within a paragraph, baseline-to-baseline
         distance must be ≥ 1.20 × the paragraph's median cap-height
         (CLP/GHS legibility rule of thumb).
      b) `font_too_small` — the paragraph's median cap-height in mm
         must be ≥ *min_cap_height_mm* (CLP Annex I §1.2.1.4).

    Lines are grouped into paragraphs by language prefix, gap and
    cap-height change so that headers, signal words and inter-language
    spacing don't pollute the within-paragraph leading metric.

    *units* is ``'pixels'`` (images) or ``'inches'`` (PDFs). For pixels,
    *px_per_mm* converts; for inches, *mm_per_inch* converts (calibrated
    for scanned PDFs, 25.4 for native).
    """
    violations = []
    if units == 'inches':
        mm_per_unit = mm_per_inch
    elif px_per_mm > 0:
        mm_per_unit = 1.0 / px_per_mm   # mm per pixel
    else:
        mm_per_unit = 0.0

    for page in pages:
        lines = page.lines or []
        if len(lines) < 2:
            continue

        # Build per-line metrics: (top_y, polygon_height, cap_height, text, polygon)
        line_metrics = []
        for line in lines:
            poly = line.polygon
            if not poly or len(poly) < 8:
                continue
            if region and not line_in_region(poly, region):
                continue
            if _DIMENSION_ANNOTATION_RE.match(line.content.strip()):
                continue
            top_y = polygon_top_y(poly)
            height = polygon_height(poly)
            cap_h = _line_cap_height(line)
            if cap_h <= 0:
                cap_h = height * (1 - DESCENDER_RATIO)
            line_metrics.append(
                (top_y, height, cap_h, line.content[:80], poly))

        line_metrics.sort(key=lambda m: m[0])
        paragraphs = _group_paragraphs(line_metrics)

        for para in paragraphs:
            if not para:
                continue

            caps = sorted(m[2] for m in para if m[2] > 0)
            if not caps:
                continue
            para_cap = caps[len(caps) // 2]   # median cap-height

            # ----- (b) Absolute font-size check (per paragraph) ------------
            if mm_per_unit > 0:
                cap_mm = para_cap * mm_per_unit
                if cap_mm < min_cap_height_mm:
                    bb_first = _polygon_bbox(para[0][4]) or {}
                    bb_last = _polygon_bbox(para[-1][4]) or {}
                    bbox_para = None
                    if bb_first and bb_last:
                        x_mins = [(_polygon_bbox(m[4]) or {}).get("x_min")
                                  for m in para]
                        x_maxs = [(_polygon_bbox(m[4]) or {}).get("x_max")
                                  for m in para]
                        x_mins = [v for v in x_mins if v is not None]
                        x_maxs = [v for v in x_maxs if v is not None]
                        if x_mins and x_maxs:
                            bbox_para = {
                                "x_min": round(min(x_mins), 3),
                                "y_min": bb_first.get("y_min"),
                                "x_max": round(max(x_maxs), 3),
                                "y_max": bb_last.get("y_max"),
                            }
                    violations.append({
                        "type": "font_too_small",
                        "page": page.page_number,
                        "cap_height_mm": round(cap_mm, 2),
                        "cap_height_pt": round(cap_mm / 0.3528, 1),
                        "required_cap_height_mm": min_cap_height_mm,
                        "first_line": para[0][3],
                        "last_line": para[-1][3],
                        "line_count": len(para),
                        "bbox": bbox_para,
                    })

            # ----- (a) Per-paragraph leading check -------------------------
            if para_cap <= 0:
                continue
            for i in range(1, len(para)):
                prev_top, prev_h, _, prev_text, prev_poly = para[i - 1]
                curr_top, curr_h, _, curr_text, curr_poly = para[i]

                prev_bl = polygon_baseline_y(prev_poly)
                curr_bl = polygon_baseline_y(curr_poly)
                bl_gap = curr_bl - prev_bl
                if bl_gap <= 0:
                    continue

                bl_ratio = bl_gap / para_cap
                if bl_ratio >= 1.20:
                    continue

                # Legacy top-to-top ratio kept for back-compat reporting.
                top_gap = curr_top - prev_top
                avg_h = (prev_h + curr_h) / 2.0
                legacy_ratio = top_gap / avg_h if avg_h > 0 else 0.0

                entry = {
                    "type": "tight_leading",
                    "page": page.page_number,
                    "line_above": prev_text,
                    "line_below": curr_text,
                    "baseline_ratio": round(bl_ratio, 3),
                    "spacing_ratio": round(legacy_ratio, 3),
                    "required_ratio": 1.20,
                    "baseline_gap_raw": round(bl_gap, 4),
                    "cap_height_raw": round(para_cap, 4),
                    "gap_raw": round(top_gap, 4),
                    "avg_line_height_raw": round(avg_h, 4),
                }
                bbox_above = _polygon_bbox(prev_poly)
                bbox_below = _polygon_bbox(curr_poly)
                if bbox_above:
                    entry["bbox_above"] = bbox_above
                if bbox_below:
                    entry["bbox_below"] = bbox_below
                if mm_per_unit > 0:
                    entry["baseline_gap_mm"] = round(bl_gap * mm_per_unit, 2)
                    entry["cap_height_mm"] = round(para_cap * mm_per_unit, 2)
                    entry["cap_height_pt"] = round(
                        para_cap * mm_per_unit / 0.3528, 1)
                    entry["gap_mm"] = round(top_gap * mm_per_unit, 2)
                    entry["avg_line_height_mm"] = round(avg_h * mm_per_unit, 2)
                    entry["avg_line_height_pt"] = round(
                        avg_h * mm_per_unit / 0.3528, 1)
                violations.append(entry)

    return violations


# ---------------------------------------------------------------------------
# Check 3 – Single font family (confidence-aware)
# ---------------------------------------------------------------------------

# Map known system fonts to broad categories
FONT_CATEGORIES = {
    "Tahoma": "sans-serif", "Arial": "sans-serif", "Helvetica": "sans-serif",
    "Segoe UI": "sans-serif", "Calibri": "sans-serif", "Verdana": "sans-serif",
    "Georgia": "serif", "Times New Roman": "serif", "Baskerville": "serif",
    "Palatino": "serif", "Garamond": "serif",
    "Courier New": "monospace", "Consolas": "monospace",
}

# Minimum confidence to consider a font detection reliable (category check)
MIN_FONT_CONFIDENCE = 0.4
# Minimum characters for a font detection to count as meaningful
MIN_FONT_CHARS = 2
# Family clustering uses a stricter threshold because similarFontFamily is
# noisier than the category suffix.
MIN_FAMILY_CONFIDENCE = 0.6
# Minimum weighted-share of the dominant family cluster for the artwork to
# be considered "single family". Below this we emit a wrong_family violation.
SINGLE_FAMILY_THRESHOLD_PCT = 80.0

# Equivalence groups: visually-interchangeable fonts that DI may swap between.
# Each font name (lower-case, no weight/style suffix) maps to a canonical
# cluster label. Fonts not listed map to themselves.
FAMILY_CLUSTERS = {
    # Neo-grotesque sans
    "arial": "arial-like",
    "helvetica": "arial-like",
    "helvetica neue": "arial-like",
    "liberation sans": "arial-like",
    "nimbus sans": "arial-like",
    "swiss": "arial-like",
    # Humanist sans
    "verdana": "verdana-like",
    "tahoma": "verdana-like",
    "geneva": "verdana-like",
    # Microsoft UI sans
    "segoe ui": "segoe-like",
    "calibri": "segoe-like",
    # Transitional serif
    "times new roman": "times-like",
    "times": "times-like",
    "liberation serif": "times-like",
    "nimbus roman": "times-like",
    # Old-style serif
    "georgia": "georgia-like",
    "palatino": "georgia-like",
    "book antiqua": "georgia-like",
    # Slab / typewriter mono
    "courier new": "courier-like",
    "courier": "courier-like",
    "consolas": "courier-like",
    "lucida console": "courier-like",
}

# Style/weight suffixes to strip when normalising a primary font name
_FONT_STYLE_SUFFIXES = (
    " bold", " italic", " oblique", " light", " medium", " regular",
    " black", " heavy", " thin", " semibold", " demibold", " extrabold",
    " condensed", " narrow", " mt", " ms",
)


def _normalise_font_name(name: str | None) -> str:
    """Lower-case and strip common weight/style suffixes from a font name."""
    if not name:
        return ""
    n = name.strip().lower()
    changed = True
    while changed:
        changed = False
        for suf in _FONT_STYLE_SUFFIXES:
            if n.endswith(suf):
                n = n[: -len(suf)].strip()
                changed = True
    return n


def _get_family_cluster(primary_font: str | None) -> str:
    """Return the cluster label for a primary font name (or the name itself)."""
    norm = _normalise_font_name(primary_font)
    if not norm:
        return "unknown"
    return FAMILY_CLUSTERS.get(norm, norm)


def _is_symbol_text(text: str) -> bool:
    """Return True if the text contains no actual letters (only symbols, digits, punctuation)."""
    return not any(ch.isalpha() for ch in text)


# CSS generic family keywords that DI appends as the last token of
# similarFontFamily (e.g. "Bookman Old Style, serif").
GENERIC_FAMILIES = {"serif", "sans-serif", "monospace", "cursive", "fantasy"}


def _get_primary_font(font_family_str: str) -> str | None:
    """Extract the primary (first) font name from a CSS-like font stack."""
    if not font_family_str:
        return None
    return font_family_str.split(",")[0].strip()


def _get_font_category(font_family_str: str | None) -> str:
    """Map a DI similarFontFamily value to a broad category.

    Prefers the CSS generic family suffix that DI emits as the last token
    (e.g. ``"Bookman Old Style, serif"`` -> ``"serif"``). Falls back to the
    hard-coded FONT_CATEGORIES table only when no generic suffix is present.
    """
    if not font_family_str:
        return "unknown"
    tokens = [t.strip() for t in font_family_str.split(",") if t.strip()]
    if not tokens:
        return "unknown"
    suffix = tokens[-1].lower()
    if suffix in GENERIC_FAMILIES:
        return suffix
    # Fallback: look up the primary (first) font name
    return FONT_CATEGORIES.get(tokens[0], "unknown")


def check_single_font(styles: list, content: str,
                      lines: list = None, region: tuple = None) -> dict:
    """
    Determine whether one font family is used in the region.

    Because DI's similarFontFamily is a visual guess (not embedded metadata),
    we normalise detections to broad categories (sans-serif / serif / monospace),
    weight them by confidence × character count, and only flag a violation when
    a genuinely different category appears with meaningful confidence.

    Style (italic) and weight (bold) variations are reported separately.
    """

    # ---- Collect per-category weighted evidence ----
    # category -> {weighted_chars, raw_chars, primary_fonts: {font: weighted},
    #              snippets: [...]}
    category_evidence: dict[str, dict] = {}
    # cluster_label -> {weighted_chars, raw_chars, primary_fonts: {font: w},
    #                   snippets: [...]}
    family_clusters: dict[str, dict] = {}
    region_ranges = _in_region_offset_ranges(lines, region) if region else None

    for style in styles:
        family = getattr(style, "similar_font_family", None)
        confidence = getattr(style, "confidence", 0.0) or 0.0

        if not family:
            continue

        spans = style.spans or []
        for span in spans:
            # Filter by content offset against the in-region line spans
            # (text-based matching would leak duplicated short strings).
            if region_ranges is not None and not _span_overlaps_ranges(span, region_ranges):
                continue

            char_count = span.length
            snippet = content[span.offset: span.offset + char_count][:60]

            if confidence >= MIN_FONT_CONFIDENCE and char_count >= MIN_FONT_CHARS:
                # Skip spans that are only symbols/digits/punctuation
                if _is_symbol_text(snippet):
                    continue
                primary = _get_primary_font(family)
                cat = _get_font_category(family)
                weighted = confidence * char_count

                if cat not in category_evidence:
                    category_evidence[cat] = {
                        "weighted_chars": 0.0,
                        "raw_chars": 0,
                        "primary_fonts": {},
                        "font_snippets": {},  # per-font snippet lists
                    }
                ev = category_evidence[cat]
                ev["weighted_chars"] += weighted
                ev["raw_chars"] += char_count
                font_key = primary or "unknown"
                ev["primary_fonts"][font_key] = (
                    ev["primary_fonts"].get(font_key, 0.0) + weighted
                )
                if font_key not in ev["font_snippets"]:
                    ev["font_snippets"][font_key] = []
                if len(ev["font_snippets"][font_key]) < 3:
                    poly, line_text = _find_line_for_offset(span.offset, lines)
                    bbox = _polygon_bbox(poly)
                    ev["font_snippets"][font_key].append({
                        "text": snippet,
                        "font": primary,
                        "bbox": bbox,
                        "line": (line_text or "")[:120],
                        "confidence": round(confidence, 2),
                        "chars": char_count,
                    })

                # ---- Family clustering (stricter confidence threshold) ----
                if confidence >= MIN_FAMILY_CONFIDENCE and primary:
                    cluster = _get_family_cluster(primary)
                    if cluster not in family_clusters:
                        family_clusters[cluster] = {
                            "weighted_chars": 0.0,
                            "raw_chars": 0,
                            "primary_fonts": {},
                            "snippets": [],
                        }
                    fc = family_clusters[cluster]
                    fc["weighted_chars"] += weighted
                    fc["raw_chars"] += char_count
                    fc["primary_fonts"][primary] = (
                        fc["primary_fonts"].get(primary, 0.0) + weighted
                    )
                    if len(fc["snippets"]) < 5:
                        poly, line_text = _find_line_for_offset(
                            span.offset, lines)
                        bbox = _polygon_bbox(poly)
                        fc["snippets"].append({
                            "text": snippet,
                            "font": primary,
                            "bbox": bbox,
                            "line": (line_text or "")[:120],
                            "confidence": round(confidence, 2),
                            "chars": char_count,
                        })

    # ---- Determine dominant category ----
    if not category_evidence:
        return {
            "passed": True,
            "dominant_category": "unknown",
            "dominant_confidence": 0.0,
            "CategoriesTotalCharsAnalysed": 0,
            "category_breakdown": [],
            "violations": [],
            "violation_count": 0,
        }

    total_weighted = sum(e["weighted_chars"] for e in category_evidence.values())
    sorted_cats = sorted(category_evidence.items(),
                         key=lambda x: x[1]["weighted_chars"], reverse=True)
    dominant_cat = sorted_cats[0][0]
    dominant_pct = (sorted_cats[0][1]["weighted_chars"] / total_weighted * 100
                    if total_weighted > 0 else 0)

    # ---- Build category breakdown ----
    category_breakdown = []
    for cat, ev in sorted_cats:
        top_font = max(ev["primary_fonts"].items(), key=lambda x: x[1])[0]
        pct = ev["weighted_chars"] / total_weighted * 100 if total_weighted > 0 else 0
        # Per-font breakdown within category
        sorted_fonts = sorted(ev["primary_fonts"].items(), key=lambda x: x[1], reverse=True)
        font_details = []
        for fname, fweighted in sorted_fonts:
            fpct = fweighted / total_weighted * 100 if total_weighted > 0 else 0
            font_details.append({
                "font": fname,
                "weighted_pct": round(fpct, 1),
            })

        # Merge per-font snippets into a flat examples list
        all_snippets = []
        for fname, fweighted in sorted_fonts:
            all_snippets.extend(ev["font_snippets"].get(fname, []))

        category_breakdown.append({
            "category": cat,
            "weighted_pct": round(pct, 1),
            "raw_chars": ev["raw_chars"],
            "top_primary_font": top_font,
            "all_primary_fonts": list(ev["primary_fonts"].keys()),
            "font_details": font_details,
            "examples": all_snippets,
        })

    # ---- Required category ----
    required_category = "sans-serif"
    is_required_category = dominant_cat == required_category

    # ---- Violations: non-dominant categories with meaningful presence ----
    violations = []
    for cat, ev in sorted_cats[1:]:
        if cat == "unknown":
            continue
        pct = ev["weighted_chars"] / total_weighted * 100 if total_weighted > 0 else 0
        top_font = max(ev["primary_fonts"].items(), key=lambda x: x[1])[0]
        viol_snippets = []
        for fname in ev["font_snippets"]:
            viol_snippets.extend(ev["font_snippets"][fname])
        violations.append({
            "type": "wrong_category",
            "category": cat,
            "different_from": dominant_cat,
            "weighted_pct": round(pct, 1),
            "raw_chars": ev["raw_chars"],
            "top_primary_font": top_font,
            "examples": viol_snippets,
        })

    # Also flag if dominant is not sans-serif
    if not is_required_category and dominant_cat != "unknown":
        violations.insert(0, {
            "type": "not_sans_serif",
            "dominant_category": dominant_cat,
            "required_category": required_category,
            "weighted_pct": round(dominant_pct, 1),
        })

    # ---- Family-cluster analysis (cross-category) ----
    family_total = sum(c["weighted_chars"] for c in family_clusters.values())
    sorted_clusters = sorted(family_clusters.items(),
                             key=lambda x: x[1]["weighted_chars"], reverse=True)
    family_breakdown = []
    for cluster, fc in sorted_clusters:
        pct = fc["weighted_chars"] / family_total * 100 if family_total > 0 else 0
        top_font = max(fc["primary_fonts"].items(),
                       key=lambda x: x[1])[0] if fc["primary_fonts"] else cluster
        family_breakdown.append({
            "cluster": cluster,
            "weighted_pct": round(pct, 1),
            "raw_chars": fc["raw_chars"],
            "top_primary_font": top_font,
            "primary_fonts": list(fc["primary_fonts"].keys()),
            "examples": fc["snippets"],
        })

    if sorted_clusters:
        dominant_cluster, dominant_fc = sorted_clusters[0]
        family_dominant_pct = (dominant_fc["weighted_chars"] / family_total * 100
                               if family_total > 0 else 0)
        family_top_font = max(dominant_fc["primary_fonts"].items(),
                              key=lambda x: x[1])[0] if dominant_fc["primary_fonts"] else dominant_cluster
    else:
        dominant_cluster = "unknown"
        family_dominant_pct = 0.0
        family_top_font = None

    # Emit a wrong_family violation when no single cluster dominates.
    if (sorted_clusters
            and family_dominant_pct < SINGLE_FAMILY_THRESHOLD_PCT
            and len(sorted_clusters) > 1):
        other_clusters = []
        for cluster, fc in sorted_clusters[1:]:
            pct = fc["weighted_chars"] / family_total * 100 if family_total > 0 else 0
            if pct < 1.0:
                continue
            top_font = max(fc["primary_fonts"].items(),
                           key=lambda x: x[1])[0] if fc["primary_fonts"] else cluster
            other_clusters.append({
                "cluster": cluster,
                "weighted_pct": round(pct, 1),
                "top_primary_font": top_font,
                "examples": fc["snippets"][:3],
            })
        if other_clusters:
            violations.append({
                "type": "wrong_family",
                "dominant_cluster": dominant_cluster,
                "dominant_top_primary_font": family_top_font,
                "dominant_weighted_pct": round(family_dominant_pct, 1),
                "threshold_pct": SINGLE_FAMILY_THRESHOLD_PCT,
                "other_clusters": other_clusters,
            })

    return {
        "passed": len(violations) == 0,
        "required_category": required_category,
        "is_required_category": is_required_category,
        "dominant_category": dominant_cat,
        "dominant_confidence_pct": round(dominant_pct, 1),
        "total_chars_analysed": sum(e["raw_chars"] for e in category_evidence.values()),
        "category_breakdown": category_breakdown,
        "family_dominant_cluster": dominant_cluster,
        "family_dominant_top_primary_font": family_top_font,
        "family_dominant_pct": round(family_dominant_pct, 1),
        "family_threshold_pct": SINGLE_FAMILY_THRESHOLD_PCT,
        "family_breakdown": family_breakdown,
        "violations": violations,
        "violation_count": len(violations),
    }


# ---------------------------------------------------------------------------
# Check 5 – Minimum CLP label area (per package capacity)
# ---------------------------------------------------------------------------

# Capacity literal: e.g. "750 ml", "1L", "1,5 L", "5 liters", "50 cl", "2 dl".
# Decimal separator may be "." or ",". Unit is required.
_CAPACITY_RE = re.compile(
    r'(?<![\w.,])(\d{1,5})(?:[.,](\d{1,3}))?\s*'
    r'(ml|cl|dl|l|liters?|litres?)\b',
    re.IGNORECASE,
)

# CLP Annex I §1.2.1.4 minimum label-size table.
# Each entry: (max_capacity_l, min_w_mm, min_h_mm, is_hard_requirement, label).
# is_hard_requirement=False ⇒ "if possible, at least…" (warning).
_CLP_LABEL_BRACKETS = [
    (0.5,    52,  74, False, "≤ 0.5 L"),
    (3.0,    52,  74, False, "> 0.5 – 3 L"),
    (50.0,   74, 105, True,  "> 3 – 50 L"),
    (500.0, 105, 148, True,  "> 50 – 500 L"),
    (float("inf"), 148, 210, True, "> 500 L"),
]


def extract_capacity_liters(pages: list) -> tuple[float, str] | None:
    """Scan OCR lines for a package capacity (ml/cl/dl/l) and return
    ``(liters, source_text)`` for the most likely pack volume.

    Returns None when no capacity-shaped token is found.

    Heuristics, in priority order:
      1. Standalone tokens (whole line is just the value, e.g. ``"4L"``)
         beat tokens embedded in sentences (which are typically dosage
         ratios like ``"5ml/5L vody"``).
      2. Among standalone matches, the one printed in the LARGEST text
         wins, because the pack's nominal volume is the dominant
         capacity claim on the label. Polygon height (in native page
         units) is used as the proxy for text size.
      3. Among embedded matches (fallback when no standalone exists),
         the largest numeric value wins.
    """
    unit_to_l = {
        "ml": 0.001, "cl": 0.01, "dl": 0.1,
        "l": 1.0, "liter": 1.0, "liters": 1.0, "litre": 1.0, "litres": 1.0,
    }
    # standalone: (text_height, liters, source) — sorted by height desc
    best_standalone: tuple[float, float, str] | None = None
    best_embedded: tuple[float, str] | None = None

    for page in pages:
        for line in (page.lines or []):
            text = line.content or ""
            stripped = text.strip()
            poly = line.polygon
            line_h = polygon_height(poly) if (poly and len(poly) >= 8) else 0.0
            for m in _CAPACITY_RE.finditer(text):
                whole, frac, unit = m.group(1), m.group(2), m.group(3).lower()
                num = float(f"{whole}.{frac}") if frac else float(whole)
                liters = num * unit_to_l[unit]
                if not (0.01 <= liters <= 10000):
                    continue
                is_standalone = stripped.lower().replace(" ", "") == \
                    m.group(0).lower().replace(" ", "")
                if is_standalone:
                    if best_standalone is None or line_h > best_standalone[0]:
                        best_standalone = (line_h, liters, m.group(0))
                else:
                    if best_embedded is None or liters > best_embedded[0]:
                        best_embedded = (liters, m.group(0))

    if best_standalone is not None:
        return best_standalone[1], best_standalone[2]
    return best_embedded


def min_label_dims_mm(capacity_l: float) -> tuple[int, int, bool, str]:
    """Return (min_w_mm, min_h_mm, is_hard_requirement, bracket_label)."""
    for max_cap, w, h, hard, label in _CLP_LABEL_BRACKETS:
        if capacity_l <= max_cap:
            return w, h, hard, label
    # Unreachable (last bracket is +inf), but keep mypy happy.
    return 148, 210, True, "> 500 L"


def _region_dims_native(region: tuple, region_corners) -> tuple[float, float]:
    """Return (width, height) of the CLP block in native page units.

    Prefers rotated-rect edge lengths from *region_corners* (TL, TR, BR,
    BL) so that a sideways-printed CLP block is measured along its true
    text axes. Falls back to the axis-aligned bbox when corners are
    missing.
    """
    if region_corners and len(region_corners) == 4:
        (x0, y0), (x1, y1), (x2, y2), _ = region_corners
        w = math.hypot(x1 - x0, y1 - y0)  # TL→TR
        h = math.hypot(x2 - x1, y2 - y1)  # TR→BR
        if w > 0 and h > 0:
            return w, h
    return region[2] - region[0], region[3] - region[1]


def check_clp_label_area(
    region: tuple | None,
    region_corners,
    is_pdf: bool,
    px_per_mm: float,
    mm_per_inch: float,
    capacity_l: float | None,
    capacity_source: str | None,
) -> dict:
    """Verify the CLP block area meets the CLP/GHS minimum-label-size table."""
    result: dict = {
        "passed": False,
        "capacity_l": capacity_l,
        "capacity_source": capacity_source,
        "capacity_assumed": False,
    }

    if region is None:
        result["error"] = "CLP block not detected — cannot measure area."
        return result

    w_native, h_native = _region_dims_native(region, region_corners)

    if is_pdf:
        w_mm = w_native * mm_per_inch
        h_mm = h_native * mm_per_inch
    elif px_per_mm > 0:
        w_mm = w_native / px_per_mm
        h_mm = h_native / px_per_mm
    else:
        result["error"] = "No mm calibration available — cannot measure area."
        return result

    area_mm2 = w_mm * h_mm

    # Default to strictest bracket when capacity is unknown.
    if capacity_l is None:
        capacity_for_lookup = 3.0
        result["capacity_assumed"] = True
    else:
        capacity_for_lookup = capacity_l

    min_w, min_h, hard, bracket_label = min_label_dims_mm(capacity_for_lookup)
    required_area = float(min_w * min_h)

    passed_area = area_mm2 >= required_area
    # When the requirement is a "soft" bracket (≤ 3 L), a shortfall is a
    # warning rather than a fail.
    result.update({
        "passed": bool(passed_area or not hard),
        "warning": bool(not passed_area and not hard),
        "hard_requirement": hard,
        "width_mm": round(w_mm, 1),
        "height_mm": round(h_mm, 1),
        "area_mm2": round(area_mm2, 1),
        "required_width_mm": min_w,
        "required_height_mm": min_h,
        "required_area_mm2": round(required_area, 1),
        "bracket_label": bracket_label,
    })
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def analyse_artwork(image_path: str, capacity_l_override: float | None = None):
    load_dotenv()
    endpoint = os.environ.get("AZURE_DI_ENDPOINT")
    key = os.environ.get("AZURE_DI_KEY")

    if not endpoint:
        print("ERROR: Set AZURE_DI_ENDPOINT (and either AZURE_DI_KEY or sign in via `az login`).")
        sys.exit(1)

    image_path = Path(image_path)
    if not image_path.exists():
        print(f"ERROR: File not found: {image_path}")
        sys.exit(1)

    print(f"Analysing artwork: {image_path}\n")

    # ---- Determine content type ----
    suffix = image_path.suffix.lower()
    is_pdf = suffix == ".pdf"
    content_type = "application/pdf" if is_pdf else "application/octet-stream"

    # ---- Calibrate pixel-to-mm scale from dimension arrows ----
    px_per_mm = 0.0
    if not is_pdf:
        px_per_mm = calibrate_from_arrows(str(image_path))

    client = DocumentIntelligenceClient(endpoint=endpoint, credential=get_di_credential())

    with open(image_path, "rb") as f:
        poller = client.begin_analyze_document(
            model_id="prebuilt-layout",
            body=f,
            features=[DocumentAnalysisFeature.STYLE_FONT],
            content_type=content_type,
        )

    result = poller.result()

    content = result.content or ""
    styles = result.styles or []
    pages = result.pages or []

    # ---- Scanned PDF: calibrate from dimension arrows ----
    mm_per_inch_actual = 25.4
    is_scanned = False
    artwork_bbox_pixels = None  # (x_min, y_min, x_max, y_max) in render pixels
    rendered_path = None
    if is_pdf:
        is_scanned = _is_scanned_pdf(str(image_path))
        # Render once and reuse for both calibration and artwork-bbox detection.
        rendered_path = _render_pdf_page(str(image_path))
        if is_scanned:
            all_dims_raw = extract_dimensions(pages)
            h_raw = [d for d in all_dims_raw if d["direction"] == "horizontal"]
            v_raw = [d for d in all_dims_raw if d["direction"] == "vertical"]
            h_cal = max((d["value_mm"] for d in h_raw), default=160)
            v_cal = max((d["value_mm"] for d in v_raw), default=230)
            rendered_scale = calibrate_from_arrows(
                rendered_path, h_mm=h_cal, v_mm=v_cal)
            if rendered_scale > 0:
                mm_per_inch_actual = _RENDER_DPI / rendered_scale

    # ---- Detect the CLP/GHS regulatory text block ----
    region, region_corners = find_clp_block(pages)
    all_lines = []
    for pg in pages:
        all_lines.extend(pg.lines or [])

    # ---- Artwork bbox (back panel — bracketing the CLP block) ----
    clp_region_px = None
    if region is not None:
        if is_pdf:
            clp_region_px = (
                region[0] * _RENDER_DPI,
                region[1] * _RENDER_DPI,
                region[2] * _RENDER_DPI,
                region[3] * _RENDER_DPI,
            )
        else:
            clp_region_px = region
    if is_pdf:
        artwork_bbox_pixels = detect_artwork_bbox_pixels(
            rendered_path, clp_region_px=clp_region_px)
    else:
        artwork_bbox_pixels = detect_artwork_bbox_pixels(
            str(image_path), clp_region_px=clp_region_px)

    # ---- Extract artwork dimensions ----
    # First try the back-side (CLP-side) only. If no arrows are present
    # there (common: the proof shows arrows only on the front face), fall
    # back to ALL detected dimensions on the page — the back side has
    # the same physical size as the front, so those values still apply.
    detected_dims = extract_dimensions(pages, clp_region=region)
    if not detected_dims:
        detected_dims = extract_dimensions(pages, clp_region=None)
    h_dims = [d for d in detected_dims if d["direction"] == "horizontal"]
    v_dims = [d for d in detected_dims if d["direction"] == "vertical"]

    # ---- Fallback artwork bbox.
    # When pixel-based arrow detection fails, derive the back panel
    # rectangle from the detected dimension arrows. The arrows are
    # usually drawn on the FRONT face; the back face has the same
    # physical size, so we:
    #   1. Take the largest horizontal arrow value as panel WIDTH (mm)
    #      and the largest vertical arrow value as panel HEIGHT (mm).
    #   2. Locate the FRONT panel from the arrow LABEL positions:
    #        - horizontal label sits above the arrow → its cx ≈ panel
    #          center X; the panel top is just below the label.
    #        - vertical label sits left of the arrow → its cy ≈ panel
    #          center Y; the panel left is just right of the label.
    #   3. Mirror that rectangle across the page's vertical centerline
    #      to the side that contains the CLP block — that is the back
    #      panel. ----
    if artwork_bbox_pixels is None and region is not None and is_pdf:
        artwork_bbox_pixels = artwork_bbox_from_dimensions(
            rendered_path, region, detected_dims, pages)

    # Clean up the rendered page now that all pixel scans are done.
    if rendered_path is not None and os.path.exists(rendered_path):
        try:
            os.unlink(rendered_path)
        except OSError:
            pass

    print("=" * 60)
    print("ARTWORK DIMENSIONS (backside)")
    print("=" * 60)
    if detected_dims:
        if h_dims:
            h_vals = ", ".join(f"{d['value_mm']} mm" for d in h_dims)
            print(f"  Horizontal: {h_vals}")
        if v_dims:
            v_vals = ", ".join(f"{d['value_mm']} mm" for d in v_dims)
            print(f"  Vertical:   {v_vals}")
        if not h_dims and not v_dims:
            print("  (no dimensions classified)")
    else:
        print("  WARNING: No dimension annotations detected.")

    if is_pdf:
        page0 = pages[0] if pages else None
        if page0:
            print(f"  Page size:  {page0.width:.2f} × {page0.height:.2f} {page0.unit}")
        if is_scanned:
            print(f"  Scanned PDF: calibrated {mm_per_inch_actual:.2f} mm/inch"
                  f" (native = 25.4)")
        print("  Coordinate unit: inches (PDF)")
    else:
        if px_per_mm > 0:
            print(f"  Calibration: {px_per_mm:.3f} px/mm")
        else:
            print("  WARNING: Could not detect dimension arrows — sizes in pixels only.")
    print()

    if region:
        print(f"Region of interest (CLP block): "
              f"x=[{region[0]:.0f}-{region[2]:.0f}] "
              f"y=[{region[1]:.0f}-{region[3]:.0f}]")
    else:
        print("WARNING: Could not find CLP block – checking entire image.")
    print()

    # ---- Check 1: Text colours ----
    print("=" * 60)
    print("CHECK 1: Text in black on white background")
    print("=" * 60)
    color_violations = check_text_colors(styles, content, all_lines, region)
    if color_violations:
        print(f"  FAIL – {len(color_violations)} violation(s) found:\n")
        for v in color_violations:
            print(f"  • [{v['type']}] expected={v['expected']}, actual={v['actual']}")
            print(f"    text: \"{v['text']}\"")
    else:
        print("  PASS – All detected text is black on white.\n")

    # ---- Check 2: Line spacing ----
    print()
    print("=" * 60)
    print("CHECK 2: Line spacing >= 120% of font size")
    print("=" * 60)
    line_units = 'inches' if is_pdf else 'pixels'
    spacing_violations = check_line_spacing(pages, region, px_per_mm, units=line_units,
                                            mm_per_inch=mm_per_inch_actual)
    if spacing_violations:
        tight = [v for v in spacing_violations if v.get("type") == "tight_leading"]
        small = [v for v in spacing_violations if v.get("type") == "font_too_small"]
        print(f"  FAIL – {len(spacing_violations)} violation(s) found "
              f"({len(tight)} tight leading, {len(small)} font too small):\n")
        for v in tight:
            size_info = ""
            if "cap_height_mm" in v:
                size_info = (f"  cap≈{v['cap_height_mm']}mm "
                             f"({v['cap_height_pt']}pt), "
                             f"baseline gap={v.get('baseline_gap_mm', '?')}mm")
            print(f"  • Page {v['page']}: baseline ratio = {v['baseline_ratio']} "
                  f"(need >= {v['required_ratio']}){size_info}")
            print(f"    legacy top-to-top ratio = {v['spacing_ratio']}")
            print(f"    line above: \"{v['line_above']}\"")
            print(f"    line below: \"{v['line_below']}\"")
        for v in small:
            cap_mm = v.get("cap_height_mm", "?")
            cap_pt = v.get("cap_height_pt", "?")
            req = v.get("required_cap_height_mm", CLP_MIN_CAP_HEIGHT_MM)
            print(f"  • Page {v['page']}: cap-height = {cap_mm}mm ({cap_pt}pt) "
                  f"– below CLP minimum {req}mm")
            print(f"    paragraph ({v['line_count']} line(s)) starts: "
                  f"\"{v['first_line']}\"")
            if v['line_count'] > 1:
                print(f"    paragraph ends:   \"{v['last_line']}\"")
    else:
        print("  PASS – All paragraphs meet the 120% leading rule "
              f"and >= {CLP_MIN_CAP_HEIGHT_MM}mm cap-height.\n")

    # ---- Check 3: Single font family ----
    print()
    print("=" * 60)
    print("CHECK 3: Single font family")
    print("=" * 60)
    font_result = check_single_font(styles, content, all_lines, region)
    print(f"  Total characters analysed: {font_result['total_chars_analysed']}")
    print()

    if font_result["category_breakdown"]:
        print("  Font breakdown:")
        for cb in font_result["category_breakdown"]:
            print(f"    • {cb['category']}: {cb['weighted_pct']}% "
                  f"(top font: {cb['top_primary_font']}, {cb['raw_chars']} chars)")
            for ex in cb.get("examples", []):
                label = ex["text"] if isinstance(ex, dict) else ex
                print(f"      example: \"{label}\"")
        print()

    # Collect all distinct primary fonts (ignoring "unknown")
    all_fonts = set()
    for cb in font_result.get("category_breakdown", []):
        if cb["category"] != "unknown":
            all_fonts.update(cb.get("all_primary_fonts", []))

    # Determine top font and its share
    TOP_FONT_THRESHOLD = 75.0  # % required for pass
    top_font_name = "unknown"
    top_font_pct = 0.0
    bd = font_result.get("category_breakdown", [])
    if bd and bd[0].get("font_details"):
        top_font_name = bd[0]["font_details"][0]["font"]
        top_font_pct = bd[0]["font_details"][0]["weighted_pct"]

    check3_passed = top_font_pct >= TOP_FONT_THRESHOLD

    if check3_passed:
        print(f"  PASS – Top font: {top_font_name} ({top_font_pct}% >= {TOP_FONT_THRESHOLD}% threshold)")
    else:
        print(f"  FAIL – Top font: {top_font_name} ({top_font_pct}% < {TOP_FONT_THRESHOLD}% threshold)")
    if len(all_fonts) > 1:
        print(f"  Fonts detected: {', '.join(sorted(all_fonts))}")
    print()

    # ---- Check 4: No serifs ----
    print()
    print("=" * 60)
    print("CHECK 4: No serif fonts")
    print("=" * 60)
    SERIF_THRESHOLD = 1.0  # % below which serifs are acceptable
    serif_entries = [cb for cb in font_result.get("category_breakdown", [])
                     if cb["category"] == "serif"]
    serif_total_pct = sum(s["weighted_pct"] for s in serif_entries)
    check4_passed = serif_total_pct < SERIF_THRESHOLD

    if serif_entries:
        for sv in serif_entries:
            print(f"  Serif font detected: {sv['top_primary_font']} "
                  f"({sv['weighted_pct']}%, {sv['raw_chars']} chars)")
            for ex in sv.get("examples", []):
                label = ex["text"] if isinstance(ex, dict) else ex
                print(f"    example: \"{label}\"")
        if check4_passed:
            print(f"  PASS – Serif share {serif_total_pct}% < {SERIF_THRESHOLD}% threshold")
        else:
            print(f"  FAIL – Serif share {serif_total_pct}% >= {SERIF_THRESHOLD}% threshold")
    else:
        print("  PASS – No serif fonts detected.")
    print()

    # ---- Check 5: CLP label minimum area ----
    print()
    print("=" * 60)
    print("CHECK 5: CLP label minimum area")
    print("=" * 60)
    auto_capacity = extract_capacity_liters(pages)
    if capacity_l_override is not None:
        capacity_l = capacity_l_override
        capacity_source = f"user override ({capacity_l_override} L)"
    elif auto_capacity is not None:
        capacity_l, src = auto_capacity
        capacity_source = f"auto-detected from \"{src}\""
    else:
        capacity_l = None
        capacity_source = None

    area_result = check_clp_label_area(
        region, region_corners, is_pdf, px_per_mm,
        mm_per_inch_actual, capacity_l, capacity_source,
    )
    check5_passed = area_result.get("passed", False)
    if "error" in area_result:
        print(f"  FAIL – {area_result['error']}")
    else:
        cap_str = (f"{area_result['capacity_l']} L"
                   if area_result['capacity_l'] is not None else "unknown")
        if area_result.get("capacity_assumed"):
            cap_str += " (assumed: ≤ 3 L bracket)"
        print(f"  Capacity:        {cap_str}")
        if capacity_source:
            print(f"  Source:          {capacity_source}")
        print(f"  Bracket:         {area_result['bracket_label']}")
        print(f"  Required:        ≥ {area_result['required_width_mm']}"
              f" × {area_result['required_height_mm']} mm "
              f"({area_result['required_area_mm2']:.0f} mm²)")
        print(f"  Measured:        {area_result['width_mm']}"
              f" × {area_result['height_mm']} mm "
              f"({area_result['area_mm2']:.0f} mm²)")
        if check5_passed and not area_result.get("warning"):
            print("  PASS – CLP block area meets the minimum.")
        elif area_result.get("warning"):
            print("  WARN – Below soft minimum (\"if possible, at least\")."
                  " Pass per CLP wording but please review.")
        else:
            print("  FAIL – CLP block area below the required minimum.")
    print()

    # ---- Summary ----
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    checks = {
        "Black on white": len(color_violations) == 0,
        "Line spacing >= 120%": len(spacing_violations) == 0,
        "Single font family": check3_passed,
        "No serif fonts": check4_passed,
        "CLP label area": check5_passed,
    }
    all_pass = all(checks.values())
    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")

    print()
    if all_pass:
        print("Result: ALL CHECKS PASSED")
    else:
        print("Result: SOME CHECKS FAILED – review violations above")

    # ---- Write JSON report ----
    dimensions_info = {
        "detected": [
            {
                "value_mm": d["value_mm"],
                "direction": d["direction"],
                "text": d["text"],
                "bbox": d.get("bbox"),
            }
            for d in detected_dims
        ],
    }
    if not is_pdf and px_per_mm > 0:
        dimensions_info["px_per_mm"] = round(px_per_mm, 3)
        dimensions_info["mm_per_px"] = round(1.0 / px_per_mm, 4)
    if is_scanned:
        dimensions_info["scanned_pdf"] = True
        dimensions_info["calibrated_mm_per_inch"] = round(mm_per_inch_actual, 3)

    region_info = None
    if region:
        # Coordinates are in the page's native unit (inches for PDFs,
        # pixels for raster images). Keep enough precision for the
        # frontend to draw an accurate overlay (sub-pixel/sub-mm).
        region_info = {
            "x_min": round(region[0], 3),
            "y_min": round(region[1], 3),
            "x_max": round(region[2], 3),
            "y_max": round(region[3], 3),
            "description": "CLP/GHS regulatory safety text block",
        }
        if not is_pdf and px_per_mm > 0:
            region_info["width_mm"] = round((region[2] - region[0]) / px_per_mm, 1)
            region_info["height_mm"] = round((region[3] - region[1]) / px_per_mm, 1)
        elif is_pdf:
            region_info["width_mm"] = round((region[2] - region[0]) * mm_per_inch_actual, 1)
            region_info["height_mm"] = round((region[3] - region[1]) * mm_per_inch_actual, 1)
        if region_corners:
            region_info["corners"] = [
                [round(x, 3), round(y, 3)] for (x, y) in region_corners
            ]

    page0 = pages[0] if pages else None
    page_info = None
    if page0 is not None:
        page_info = {
            "width": page0.width,
            "height": page0.height,
            "unit": getattr(page0, "unit", None) or "pixel",
        }

    # ---- Convert artwork bbox (pixels) into page coordinate space ----
    artwork_bbox_info = None
    if artwork_bbox_pixels is not None:
        x0, y0, x1, y1 = artwork_bbox_pixels
        if is_pdf:
            # Bbox came from the rendered PDF — convert pixel → inch.
            scale = 1.0 / _RENDER_DPI
        else:
            scale = 1.0  # already in source pixels = page coords
        artwork_bbox_info = {
            "x_min": round(x0 * scale, 3),
            "y_min": round(y0 * scale, 3),
            "x_max": round(x1 * scale, 3),
            "y_max": round(y1 * scale, 3),
            "description": "Full artwork (bounded by dimension arrows)",
        }
        if is_pdf:
            artwork_bbox_info["width_mm"] = round((x1 - x0) * scale * mm_per_inch_actual, 1)
            artwork_bbox_info["height_mm"] = round((y1 - y0) * scale * mm_per_inch_actual, 1)
        elif px_per_mm > 0:
            artwork_bbox_info["width_mm"] = round((x1 - x0) / px_per_mm, 1)
            artwork_bbox_info["height_mm"] = round((y1 - y0) / px_per_mm, 1)

    report = {
        "file": str(image_path),
        "page": page_info,
        "dimensions": dimensions_info,
        "artwork_bbox": artwork_bbox_info,
        "region_of_interest": region_info,
        "checks": {
            "black_on_white": {
                "passed": len(color_violations) == 0,
                "violation_count": len(color_violations),
                "violations": color_violations,
            },
            "line_spacing_120pct": {
                "passed": len(spacing_violations) == 0,
                "violation_count": len(spacing_violations),
                "violations": spacing_violations,
            },
            "single_font_family": {
                "passed": check3_passed,
                "top_font": top_font_name,
                "top_font_pct": top_font_pct,
                "threshold_pct": TOP_FONT_THRESHOLD,
                "fonts_found": sorted(all_fonts),
                "font_breakdown": font_result.get("category_breakdown", []),
            },
            "no_serif_fonts": {
                "passed": check4_passed,
                "serif_total_pct": serif_total_pct,
                "threshold_pct": SERIF_THRESHOLD,
                "violation_count": len(serif_entries),
                "violations": serif_entries,
            },
            "clp_label_area": area_result,
        },
        "all_passed": all_pass,
    }
    report_path = image_path.with_suffix(".check_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nDetailed report saved to: {report_path}")

    return report


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "artwork-images/perwoll.png"
    cap_override = float(sys.argv[2]) if len(sys.argv) > 2 else None
    analyse_artwork(target, capacity_l_override=cap_override)
