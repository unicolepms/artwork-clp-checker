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
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from dotenv import load_dotenv
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest, DocumentAnalysisFeature
from azure.core.credentials import AzureKeyCredential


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

# Matches: "160 mm", "230 mm", "89. mm", "195. mm", "138,7", "241,4"
_DIM_WITH_UNIT_RE = re.compile(r'^(\d+)\s*\.?\s*mm$', re.IGNORECASE)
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

            # Pattern 1: number + "mm" suffix (e.g. "160 mm", "89. mm")
            m = _DIM_WITH_UNIT_RE.match(text)
            if m:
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

# CLP signal words (multilingual)
_CLP_SIGNAL_WORDS = re.compile(
    r'\b(danger|warning|'
    r'varování|pozor|nebezpečí|'        # Czech
    r'varovanie|nebezpečenstvo|'        # Slovak
    r'achtung|gefahr|'                  # German
    r'avertissement|'                   # French
    r'atención|peligro|'               # Spanish
    r'atenção|perigo|'                 # Portuguese
    r'attenzione|pericolo|'            # Italian
    r'uwaga|niebezpieczeństwo|'        # Polish
    r'veszély|figyelem|'               # Hungarian
    r'waarschuwing|gevaar)\b',         # Dutch
    re.IGNORECASE,
)

# Content markers that appear AFTER the CLP block (composition, dosage, etc.)
_POST_CLP_MARKERS = re.compile(
    r'\b(obsah|zloženie|složení|ingredients?|composition|'
    r'dávkování|dávkovanie|dosage|'
    r'contiene entre otros ingredientes|'
    r'composición|zusammensetzung|'
    r'contains among other|'
    r'tensioactivos)\b',
    re.IGNORECASE,
)

# Language prefix at start of a line (e.g. "CZ:", "SK:")
_LANG_PREFIX = re.compile(r'^\s*[A-Z]{2}\s*:')


def find_clp_block(pages: list) -> tuple[float, float, float, float] | None:
    """
    Locate the CLP/GHS regulatory safety text block on the label.

    The CLP block is the complete regulatory safety section required under
    CLP/GHS regulations, including all languages as printed. It includes:
      - Signal word (Danger / Warning equivalents in any language)
      - Hazard statements (H-phrases)
      - Precautionary statements (P-phrases)
      - Supplemental EUH statements
      - First aid instructions
      - Emergency instructions
      - Poison centre / emergency contact details
      - Emergency telephone numbers
      - Toxicology or medical advice text

    It does NOT include:
      - Product descriptions or marketing text
      - Composition / ingredients lists
      - Dosage tables
      - Manufacturer / design / print metadata

    Strategy:
      1. Find the "!" GHS hazard pictogram as area anchor.
      2. Collect nearby text lines in the same column.
      3. Extend a contiguous block around the anchor.
      4. Trim the top to the first CLP signal word.
      5. Trim the bottom to exclude post-CLP content (composition, dosage).
      6. If no "!" found, fall back to scanning for signal words directly.

    Returns (x_min, y_min, x_max, y_max) in the page's native unit, or None.
    """

    for page in pages:
        lines = page.lines or []

        # Adapt thresholds to the page's coordinate system.
        # DI returns pixels for images and inches for PDFs.
        page_unit = getattr(page, "unit", None) or "pixel"
        if page_unit == "inch":
            gap_threshold = 0.25   # inches
            col_left = 4.0         # inches – max left offset from anchor
            col_right = 5.0        # inches – max right offset from anchor
        else:
            gap_threshold = 30     # pixels
            col_left = 400         # pixels
            col_right = 500        # pixels

        # ---- Step 1: Find the "!" GHS hazard pictogram ----
        bang_x = bang_y_top = bang_y_bot = None
        for line in lines:
            if line.content.strip() == "!" and line.polygon and len(line.polygon) >= 8:
                p = line.polygon
                bang_x = p[0]
                bang_y_top = min(p[1], p[3])
                bang_y_bot = max(p[5], p[7])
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
                        break

        if bang_x is None:
            continue

        bang_cy = (bang_y_top + bang_y_bot) / 2

        # ---- Step 2: Collect candidate lines in the same column ----
        candidates = []
        for ln in lines:
            p = ln.polygon
            if not p or len(p) < 8:
                continue
            if ln.content.strip() == "!":
                continue
            lx = p[0]
            if lx < bang_x - col_left or lx > bang_x + col_right:
                continue
            ly_top = min(p[1], p[3])
            ly_bot = max(p[5], p[7])
            candidates.append((ly_top, ly_bot, p, ln.content))

        if not candidates:
            return None

        candidates.sort(key=lambda c: c[0])

        # ---- Step 3: Find closest candidate to anchor ----
        anchor_idx = min(
            range(len(candidates)),
            key=lambda i: abs((candidates[i][0] + candidates[i][1]) / 2 - bang_cy),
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

        # ---- Step 5: Trim top – first line with a CLP signal word ----
        signal_idx = None
        for i in range(top_idx, bot_idx + 1):
            if _CLP_SIGNAL_WORDS.search(candidates[i][3]):
                signal_idx = i
                break

        if signal_idx is not None:
            top_idx = signal_idx
            # Include preceding line if it starts with a language prefix
            # (e.g. "CZ: Prací prostředek." before "Varování. ...")
            if signal_idx > 0:
                prev = signal_idx - 1
                gap = candidates[signal_idx][0] - candidates[prev][1]
                if gap <= gap_threshold and _LANG_PREFIX.match(candidates[prev][3]):
                    top_idx = prev

        # ---- Step 6: Trim bottom – cut before first post-CLP content ----
        # Scan forward from the signal word to find the first line that
        # matches a composition / ingredients marker and cut just before it.
        for i in range(top_idx + 1, bot_idx + 1):
            if _POST_CLP_MARKERS.search(candidates[i][3]):
                bot_idx = i - 1
                break

        # ---- Step 7: Compute bounding box ----
        block_polys = [c[2] for c in candidates[top_idx:bot_idx + 1]]

        x_min = min(p[0] for p in block_polys)
        y_min = min(min(p[1], p[3]) for p in block_polys)
        x_max = max(max(p[2], p[4]) for p in block_polys)
        y_max = max(max(p[5], p[7]) for p in block_polys)
        return (x_min, y_min, x_max, y_max)
    return None


def line_in_region(polygon: list[float], region: tuple) -> bool:
    """Return True if the line's centre falls inside the region box."""
    x_min, y_min, x_max, y_max = region
    cx = (polygon[0] + polygon[2] + polygon[4] + polygon[6]) / 4
    cy = (polygon[1] + polygon[3] + polygon[5] + polygon[7]) / 4
    return x_min <= cx <= x_max and y_min <= cy <= y_max


def span_in_region(span, content: str, lines: list, region: tuple) -> bool:
    """
    Check whether a style-span falls inside the region by matching its
    text to lines that are inside the region.
    """
    span_text = content[span.offset: span.offset + span.length]
    for line in lines:
        p = line.polygon
        if not p or len(p) < 8:
            continue
        if not line_in_region(p, region):
            continue
        if span_text in line.content:
            return True
    return False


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

    for style in styles:
        color = getattr(style, "color", None)
        bg_color = getattr(style, "background_color", None)

        if color is None and bg_color is None:
            continue

        spans = style.spans or []
        for span in spans:
            # If a region filter is active, skip spans outside it
            if region and lines and not span_in_region(span, content, lines, region):
                continue

            text_snippet = content[span.offset: span.offset + span.length][:80]
            poly, _line_txt = _find_span_line(span, content, lines, region)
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
_DIMENSION_ANNOTATION_RE = re.compile(r'^\d+\.?\s*mm$', re.IGNORECASE)


def check_line_spacing(pages: list, region: tuple = None,
                       px_per_mm: float = 0.0,
                       units: str = 'pixels',
                       mm_per_inch: float = 25.4) -> list[dict]:
    """
    For each page, compare consecutive lines to verify that the vertical
    distance between line tops >= 1.2 * average line height.

    units: 'pixels' (images) or 'inches' (PDFs).
    For pixels, px_per_mm is used to convert to mm/pt if > 0.
    For inches, *mm_per_inch* converts to mm (default 25.4 for native PDFs;
    calibrated value for scanned PDFs).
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

        # Build list of (top_y, height, text) sorted by top_y
        line_metrics = []
        for line in lines:
            poly = line.polygon
            if poly and len(poly) >= 8:
                # Skip lines outside the region of interest
                if region and not line_in_region(poly, region):
                    continue
                # Skip proof-sheet dimension annotations (e.g. "195. mm")
                if _DIMENSION_ANNOTATION_RE.match(line.content.strip()):
                    continue
                top_y = polygon_top_y(poly)
                height = polygon_height(poly)
                line_metrics.append((top_y, height, line.content[:80], poly))

        line_metrics.sort(key=lambda m: m[0])

        for i in range(1, len(line_metrics)):
            prev_top, prev_h, prev_text, prev_poly = line_metrics[i - 1]
            curr_top, curr_h, curr_text, curr_poly = line_metrics[i]

            gap = curr_top - prev_top
            avg_h = (prev_h + curr_h) / 2.0
            if avg_h <= 0:
                continue

            ratio = gap / avg_h

            # Only flag lines that are reasonably close together (same block)
            # Skip if the gap is huge (different text blocks)
            if ratio > 3.0:
                continue

            if ratio < 1.20:
                # Baseline-to-baseline estimation
                prev_bl = polygon_baseline_y(prev_poly)
                curr_bl = polygon_baseline_y(curr_poly)
                bl_gap = curr_bl - prev_bl
                bl_ratio = bl_gap / avg_h if avg_h > 0 else 0.0

                entry = {
                    "page": page.page_number,
                    "line_above": prev_text,
                    "line_below": curr_text,
                    "spacing_ratio": round(ratio, 3),
                    "baseline_ratio": round(bl_ratio, 3),
                    "required_ratio": 1.20,
                    "gap_raw": round(gap, 4),
                    "baseline_gap_raw": round(bl_gap, 4),
                    "avg_line_height_raw": round(avg_h, 4),
                }
                bbox_above = _polygon_bbox(prev_poly)
                bbox_below = _polygon_bbox(curr_poly)
                if bbox_above:
                    entry["bbox_above"] = bbox_above
                if bbox_below:
                    entry["bbox_below"] = bbox_below
                if mm_per_unit > 0:
                    entry["gap_mm"] = round(gap * mm_per_unit, 2)
                    entry["baseline_gap_mm"] = round(bl_gap * mm_per_unit, 2)
                    entry["avg_line_height_mm"] = round(avg_h * mm_per_unit, 2)
                    entry["avg_line_height_pt"] = round(avg_h * mm_per_unit / 0.3528, 1)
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

# Minimum confidence to consider a font detection reliable
MIN_FONT_CONFIDENCE = 0.4
# Minimum characters for a font detection to count as meaningful
MIN_FONT_CHARS = 2


def _is_symbol_text(text: str) -> bool:
    """Return True if the text contains no actual letters (only symbols, digits, punctuation)."""
    return not any(ch.isalpha() for ch in text)


def _get_primary_font(font_family_str: str) -> str | None:
    """Extract the primary (first) font name from a CSS-like font stack."""
    if not font_family_str:
        return None
    return font_family_str.split(",")[0].strip()


def _get_font_category(primary_font: str | None) -> str:
    """Map a font name to a broad category (sans-serif / serif / monospace)."""
    if not primary_font:
        return "unknown"
    return FONT_CATEGORIES.get(primary_font, "unknown")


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

    for style in styles:
        family = getattr(style, "similar_font_family", None)
        confidence = getattr(style, "confidence", 0.0) or 0.0

        if not family:
            continue

        spans = style.spans or []
        for span in spans:
            if region and lines and not span_in_region(span, content, lines, region):
                continue

            char_count = span.length
            snippet = content[span.offset: span.offset + char_count][:60]

            if confidence >= MIN_FONT_CONFIDENCE and char_count >= MIN_FONT_CHARS:
                # Skip spans that are only symbols/digits/punctuation
                if _is_symbol_text(snippet):
                    continue
                primary = _get_primary_font(family)
                cat = _get_font_category(primary)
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
                    poly, line_text = _find_span_line(span, content, lines, region)
                    bbox = _polygon_bbox(poly)
                    ev["font_snippets"][font_key].append({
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

    return {
        "passed": len(violations) == 0,
        "required_category": required_category,
        "is_required_category": is_required_category,
        "dominant_category": dominant_cat,
        "dominant_confidence_pct": round(dominant_pct, 1),
        "total_chars_analysed": sum(e["raw_chars"] for e in category_evidence.values()),
        "category_breakdown": category_breakdown,
        "violations": violations,
        "violation_count": len(violations),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def analyse_artwork(image_path: str):
    load_dotenv()
    endpoint = os.environ.get("AZURE_DI_ENDPOINT")
    key = os.environ.get("AZURE_DI_KEY")

    if not endpoint or not key:
        print("ERROR: Set AZURE_DI_ENDPOINT and AZURE_DI_KEY environment variables.")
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

    client = DocumentIntelligenceClient(endpoint=endpoint, credential=AzureKeyCredential(key))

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
    if is_pdf:
        is_scanned = _is_scanned_pdf(str(image_path))
        if is_scanned:
            # Use OCR-detected dimension values for calibration reference
            all_dims_raw = extract_dimensions(pages)
            h_raw = [d for d in all_dims_raw if d["direction"] == "horizontal"]
            v_raw = [d for d in all_dims_raw if d["direction"] == "vertical"]
            h_cal = max((d["value_mm"] for d in h_raw), default=160)
            v_cal = max((d["value_mm"] for d in v_raw), default=230)
            rendered_path = _render_pdf_page(str(image_path))
            try:
                rendered_scale = calibrate_from_arrows(
                    rendered_path, h_mm=h_cal, v_mm=v_cal)
                if rendered_scale > 0:
                    mm_per_inch_actual = _RENDER_DPI / rendered_scale
            finally:
                os.unlink(rendered_path)

    # ---- Detect the CLP/GHS regulatory text block ----
    region = find_clp_block(pages)
    all_lines = []
    for pg in pages:
        all_lines.extend(pg.lines or [])

    # ---- Extract artwork dimensions (backside only when CLP found) ----
    detected_dims = extract_dimensions(pages, clp_region=region)
    h_dims = [d for d in detected_dims if d["direction"] == "horizontal"]
    v_dims = [d for d in detected_dims if d["direction"] == "vertical"]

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
        print(f"  FAIL – {len(spacing_violations)} violation(s) found:\n")
        for v in spacing_violations:
            size_info = ""
            if "avg_line_height_mm" in v:
                size_info = (f"  font≈{v['avg_line_height_mm']}mm "
                             f"({v['avg_line_height_pt']}pt), "
                             f"gap={v['gap_mm']}mm")
            print(f"  • Page {v['page']}: spacing ratio = {v['spacing_ratio']} "
                  f"(need >= {v['required_ratio']}){size_info}")
            bl_info = f"baseline ratio = {v['baseline_ratio']}"
            if "baseline_gap_mm" in v:
                bl_info += f" (gap={v['baseline_gap_mm']}mm)"
            print(f"    baseline-to-baseline: {bl_info}")
            print(f"    line above: \"{v['line_above']}\"")
            print(f"    line below: \"{v['line_below']}\"")
    else:
        print("  PASS – All consecutive lines meet the 120% spacing requirement.\n")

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

    # ---- Summary ----
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    checks = {
        "Black on white": len(color_violations) == 0,
        "Line spacing >= 120%": len(spacing_violations) == 0,
        "Single font family": check3_passed,
        "No serif fonts": check4_passed,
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
            {"value_mm": d["value_mm"], "direction": d["direction"], "text": d["text"]}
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
        region_info = {
            "x_min": round(region[0]),
            "y_min": round(region[1]),
            "x_max": round(region[2]),
            "y_max": round(region[3]),
            "description": "CLP/GHS regulatory safety text block",
        }
        if not is_pdf and px_per_mm > 0:
            region_info["width_mm"] = round((region[2] - region[0]) / px_per_mm, 1)
            region_info["height_mm"] = round((region[3] - region[1]) / px_per_mm, 1)
        elif is_pdf:
            region_info["width_mm"] = round((region[2] - region[0]) * mm_per_inch_actual, 1)
            region_info["height_mm"] = round((region[3] - region[1]) * mm_per_inch_actual, 1)

    report = {
        "file": str(image_path),
        "dimensions": dimensions_info,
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
    analyse_artwork(target)
