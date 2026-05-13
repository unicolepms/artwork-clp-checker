"""
Hybrid artwork checker: Azure AI Content Understanding (CU) + Document Intelligence (DI).

CU is used for CLP-region detection, dimension extraction and informational
CLP semantics. DI (``prebuilt-layout`` + ``styleFont``) remains mandatory and
performs the four typography pass/fail checks (it is the only engine that
exposes per-span style metadata).

If CU is not configured, fails, or produces output that does not pass
sanity checks, the script silently falls back to the original
``analyse_artwork`` pipeline in :mod:`check_artwork` and records
``engine_used == "di-fallback"`` in the report.
"""

from __future__ import annotations

import os
import sys
import json
from pathlib import Path

from dotenv import load_dotenv
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import DocumentAnalysisFeature

import cu_client
from azure_auth import get_di_credential
from check_artwork import (
    _RENDER_DPI,
    _is_scanned_pdf,
    _render_pdf_page,
    _polygon_bbox,
    _CLP_SIGNAL_WORDS,
    CLP_MIN_CAP_HEIGHT_MM,
    artwork_bbox_from_dimensions,
    calibrate_from_arrows,
    detect_artwork_bbox_pixels,
    extract_dimensions,
    extract_capacity_liters,
    find_clp_block,
    check_text_colors,
    check_line_spacing,
    check_single_font,
    check_clp_label_area,
    line_in_region,
    analyse_artwork,
)


# ---------------------------------------------------------------------------
# CU analyzer schema
# ---------------------------------------------------------------------------

# Analyzer ID: keep hyphenated form (allowed in 2024-12-01-preview).
# This Foundry resource (even on 2024-12-01-preview) rejects
# /object/primitive nesting. So the schema is FLAT at the top level:
#   - clp_block is a string field (we still get its boundingRegion).
#   - boundary text + lists are sibling top-level strings.
#   - dimensions stays /array/object/primitive (the only allowed nesting).
CU_ANALYZER_ID = "artwork-clp-v11"

CU_ANALYZER_SCHEMA: dict = {
    "description": "Extract CLP/GHS regulatory block (with explicit start/end "
                   "boundaries), manufacturer and dimension-arrow annotations "
                   "from product packaging artwork.",
    "scenario": "document",
    "config": {
        "returnDetails": True,
    },
    "fieldSchema": {
        "name": "ArtworkClpFields",
        "fields": {
            "clp_block": {
                "type": "string",
                "method": "extract",
                "description": (
                    "The full CLP/GHS regulatory safety text block, extracted "
                    "verbatim from the document as ONE string concatenating "
                    "every line in reading order (across all stacked "
                    "languages). The field's boundingRegion MUST tightly "
                    "enclose this entire block."
                    "\n\nSTART BOUNDARY: the block begins at the FIRST line "
                    "containing a signal word ('Danger', 'Warning', "
                    "'Achtung', 'Attention', 'Pozor', 'Figyelem', 'Uwaga', "
                    "'Varovanie', 'Varovani', etc.) OR, if no signal word is "
                    "printed, at the first H-phrase line (e.g. 'H315 Causes "
                    "skin irritation.'). Hazard pictograms and product-name "
                    "headings are NOT part of the block."
                    "\n\nEND BOUNDARY: the block ends at the LAST regulatory "
                    "line - typically the poison-centre phone, the "
                    "manufacturer/locale URL, the final P/EUH statement, or "
                    "a batch/lot code printed immediately after. Do NOT "
                    "extend the region into ingredients/INCI lists, dosage "
                    "tables, barcodes or marketing copy that follow."
                ),
            },
            "start_text": {
                "type": "string",
                "method": "extract",
                "description": (
                    "Verbatim text of the FIRST line of the CLP block (the "
                    "line that defines the start boundary). Two valid "
                    "variants:\n"
                    "  (a) MULTI-LOCALE labels: the first line is the locale "
                    "code of the FIRST language section, optionally followed "
                    "by the product description and signal word on the same "
                    "line. Example: 'CZ - Pripravek na rucni myti nadobi. "
                    "Varovani.' Return this entire line verbatim.\n"
                    "  (b) SINGLE-LOCALE labels: there is no locale prefix; "
                    "the CLP block starts with the PRODUCT NAME (or product "
                    "description) line that immediately precedes the signal "
                    "word, e.g. 'Dixan Frescor Sensual. Achtung.' Return "
                    "that product-name line verbatim.\n"
                    "In BOTH cases the start_text is the line whose top "
                    "y-coordinate marks the top edge of the CLP bounding "
                    "region. Do NOT return a generic page-header locale "
                    "label that appears outside the regulatory block."
                ),
            },
            "end_text": {
                "type": "string",
                "method": "extract",
                "description": (
                    "Verbatim text of the LAST line of the CLP block (the "
                    "line that defines the end boundary). Usually the "
                    "contact phone, manufacturer URL or final P-phrase. Used "
                    "to verify the bottom edge of the bounding region."
                ),
            },
            "signal_word": {
                "type": "string",
                "method": "extract",
                "description": "Signal word as printed (e.g. 'Danger', "
                               "'Warning', 'Achtung', 'Pozor').",
            },
            "languages": {
                "type": "string",
                "method": "generate",
                "description": "Comma-separated ISO-639-1 codes (or 2-letter "
                               "locale codes as printed) of every language "
                               "found inside the CLP block. "
                               "Example: 'cz,sk,hu,pl,ro,md'.",
            },
            "h_phrases": {
                "type": "string",
                "method": "generate",
                "description": "Comma-separated H-phrase codes "
                               "(e.g. 'H315,H319').",
            },
            "p_phrases": {
                "type": "string",
                "method": "generate",
                "description": "Comma-separated P-phrase codes "
                               "(e.g. 'P102,P280,P305+P351+P338').",
            },
            "euh_phrases": {
                "type": "string",
                "method": "generate",
                "description": "Comma-separated EUH supplemental codes "
                               "(e.g. 'EUH208,EUH210').",
            },
            "contact_phone": {
                "type": "string",
                "method": "generate",
                "description": "Poison-centre / emergency phone number "
                               "printed in the block.",
            },
            "contact_url": {
                "type": "string",
                "method": "generate",
                "description": "Manufacturer/locale URL printed at the end "
                               "of the CLP block.",
            },
            "manufacturer": {
                "type": "string",
                "method": "generate",
                "description": "Manufacturer or distributor name as printed "
                               "inside the CLP block.",
            },
            "dimensions": {
                "type": "array",
                "method": "generate",
                "description": (
                    "Dimension annotations drawn on the proof/keyline sheet. "
                    "Each item is ONE arrow - a straight line ending in "
                    "arrowheads at BOTH ends (or T-bar/bracket terminators) "
                    "with a numeric label like '160 mm', '230mm', '40 mm' "
                    "placed beside, above, below or in a gap of the line. "
                    "Horizontal arrows measure width; vertical arrows "
                    "measure height.\n\nThe boundingRegion for each item "
                    "MUST cover the FULL extent of the arrow (from "
                    "arrowhead tip to arrowhead tip) PLUS the numeric "
                    "label. Skip plain text dimensions in body copy, "
                    "ingredient weights ('200 g'), volume marks ('500 ml'), "
                    "and ruler tick marks without an arrow."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "value_mm": {
                            "type": "string",
                            "description": "Numeric value from the label, "
                                           "in millimetres, as a plain "
                                           "string (e.g. '160'). Strip 'mm'.",
                        },
                        "axis": {
                            "type": "string",
                            "description": "'horizontal' (width) or "
                                           "'vertical' (height).",
                        },
                        "panel": {
                            "type": "string",
                            "description": "'front', 'back', 'side' or "
                                           "'unknown' if not determinable.",
                        },
                        "label_text": {
                            "type": "string",
                            "description": "Verbatim label text including "
                                           "the unit (e.g. '160 mm').",
                        },
                    },
                },
            },
        },
    },
}

# The schema follows the Content Understanding "fieldSchema" shape.
# (See CU_ANALYZER_SCHEMA above.)


# ---------------------------------------------------------------------------
# CU → DI mapping helpers
# ---------------------------------------------------------------------------

def _bounding_region_to_bbox(br: dict | list) -> tuple | None:
    """Convert a CU boundingRegion (polygon or [x,y,...] list) → (x0,y0,x1,y1).

    CU returns `boundingRegions: [{pageNumber, polygon: [x0,y0,x1,y1,...]}]`
    where ``polygon`` is a flat list of vertex coordinates in the same unit
    (inches for PDF, pixels for images) DI uses.
    """
    if isinstance(br, list) and br:
        br = br[0]
    if not isinstance(br, dict):
        return None
    poly = br.get("polygon") or br.get("boundingPolygon")
    if not poly or len(poly) < 6:
        return None
    xs = poly[0::2]
    ys = poly[1::2]
    if not xs or not ys:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _cu_field(fields: dict, name: str) -> dict | None:
    """Return the CU field object for *name*, regardless of value-key shape."""
    if not isinstance(fields, dict):
        return None
    f = fields.get(name)
    return f if isinstance(f, dict) else None


def _cu_field_value(field: dict | None):
    """Extract the value out of a CU field record (handles type-prefixed keys)."""
    if not field:
        return None
    for k in ("valueObject", "valueArray", "valueString", "valueNumber",
              "valueInteger", "valueBoolean", "value"):
        if k in field:
            return field[k]
    return None


def _cu_extract_clp(cu_result: dict) -> tuple[tuple | None, dict]:
    """Return ``(clp_bbox, clp_semantics)`` from a CU analyze result.

    *clp_bbox* is in the document's native unit (matches DI page coords) and
    is taken from the ``clp_block`` field's boundingRegion.
    *clp_semantics* is a flat dict of sibling top-level fields.
    """
    contents = (cu_result.get("result") or {}).get("contents") or []
    if not contents:
        return None, {}
    fields = (contents[0] or {}).get("fields") or {}

    clp = _cu_field(fields, "clp_block")
    bbox = None
    if clp:
        br = clp.get("boundingRegions") or clp.get("spans")
        bbox = _bounding_region_to_bbox(br) if br else None

    # Fallback: if clp_block has no region, synthesise one from the union of
    # start_text/end_text/signal_word/contact_phone/contact_url/manufacturer
    # boundingRegions (any extracted anchor inside the block).
    if bbox is None:
        anchors = []
        for anchor in ("start_text", "end_text", "signal_word",
                       "contact_phone", "contact_url", "manufacturer"):
            f = _cu_field(fields, anchor)
            if not f:
                continue
            br = f.get("boundingRegions") or f.get("spans")
            b = _bounding_region_to_bbox(br) if br else None
            if b:
                anchors.append(b)
        if anchors:
            x0 = min(a[0] for a in anchors)
            y0 = min(a[1] for a in anchors)
            x1 = max(a[2] for a in anchors)
            y1 = max(a[3] for a in anchors)
            bbox = (x0, y0, x1, y1)

    # Flat sibling fields. Comma-joined lists are split into Python lists.
    list_fields = ("languages", "h_phrases", "p_phrases", "euh_phrases")
    semantics: dict = {}
    for name in ("start_text", "end_text", "signal_word",
                 "languages", "h_phrases", "p_phrases", "euh_phrases",
                 "contact_phone", "contact_url", "manufacturer"):
        f = _cu_field(fields, name)
        if f is None:
            continue
        v = _cu_field_value(f)
        if name in list_fields:
            if isinstance(v, str) and v.strip():
                v = [s.strip() for s in v.split(",") if s.strip()]
            elif not v:
                continue
        if v not in (None, "", []):
            semantics[name] = v
    return bbox, semantics


def _cu_extract_dimensions(cu_result: dict) -> list[dict]:
    """Map CU `dimensions` array → the same dict shape as ``extract_dimensions``."""
    contents = (cu_result.get("result") or {}).get("contents") or []
    if not contents:
        return []
    fields = (contents[0] or {}).get("fields") or {}
    dims_field = _cu_field(fields, "dimensions")
    if not dims_field:
        return []
    arr = _cu_field_value(dims_field) or []
    out: list[dict] = []
    for item in arr:
        if not isinstance(item, dict):
            continue
        obj = _cu_field_value(item) if "valueObject" in item else item
        if not isinstance(obj, dict):
            continue
        val = _cu_field_value(obj.get("value_mm")) if isinstance(obj.get("value_mm"), dict) else obj.get("value_mm")
        axis = _cu_field_value(obj.get("axis")) if isinstance(obj.get("axis"), dict) else obj.get("axis")
        panel = _cu_field_value(obj.get("panel")) if isinstance(obj.get("panel"), dict) else obj.get("panel")
        if val is None or axis is None:
            continue
        try:
            value_mm = float(val)
        except (TypeError, ValueError):
            continue
        direction = "vertical" if str(axis).lower().startswith("v") else "horizontal"
        bbox_dict = None
        br = item.get("boundingRegions") if isinstance(item, dict) else None
        if br:
            b = _bounding_region_to_bbox(br)
            if b:
                bbox_dict = {
                    "x_min": round(b[0], 3),
                    "y_min": round(b[1], 3),
                    "x_max": round(b[2], 3),
                    "y_max": round(b[3], 3),
                }
        out.append({
            "value_mm": value_mm,
            "direction": direction,
            "text": f"{value_mm} mm",
            "panel": (str(panel).lower() if panel else None),
            "cx": (bbox_dict["x_min"] + bbox_dict["x_max"]) / 2 if bbox_dict else 0.0,
            "cy": (bbox_dict["y_min"] + bbox_dict["y_max"]) / 2 if bbox_dict else 0.0,
            "bbox": bbox_dict,
        })
    return out


# ---------------------------------------------------------------------------
# Sanity checks for CU CLP region
# ---------------------------------------------------------------------------

def _norm(s: str) -> str:
    """Lowercase + collapse whitespace for fuzzy line matching."""
    return " ".join((s or "").lower().split())


def _find_line_with_text(needle: str, all_lines: list):
    """Return the DI line that best matches *needle*.

    Strategy:
      1. Prefer the line whose normalized content has the LONGEST common
         substring with the normalized needle (most specific match wins,
         so a stray 2-char header line cannot beat the real multi-word
         CLP line).
      2. Require at least 6 characters of overlap (or the full needle if
         shorter) to count as a match.
    """
    n = _norm(needle)
    if not n or len(n) < 3:
        return None
    min_overlap = min(6, len(n))

    best_line = None
    best_score = 0
    for line in all_lines:
        text = _norm(getattr(line, "content", "") or "")
        if not text:
            continue
        # Common-prefix length between text and needle (or needle and text)
        # is a cheap proxy for overlap when CU returns a verbatim line.
        if n in text:
            score = len(n)
        elif text in n:
            score = len(text)
        else:
            # Longest matching prefix of either side.
            score = 0
            limit = min(len(n), len(text))
            for i in range(limit):
                if n[i] != text[i]:
                    break
                score += 1
        if score >= min_overlap and score > best_score:
            best_score = score
            best_line = line
    return best_line


def _find_lines_within_text(needle: str, all_lines: list,
                            min_chars: int = 6) -> list:
    """Return every DI line whose normalized content appears as a substring
    of *needle* (or vice versa), with at least *min_chars* of overlap.

    CU often returns ``start_text`` / ``end_text`` as a single verbatim
    string that spans MULTIPLE printed (wrapped) DI lines. Matching only
    one DI line therefore underestimates the true vertical extent of the
    boundary text. This helper returns every wrapped DI line that the
    needle covers, so the caller can union their y-ranges.
    """
    n = _norm(needle)
    if not n or len(n) < min_chars:
        return []
    out = []
    for line in all_lines:
        text = _norm(getattr(line, "content", "") or "")
        if not text or len(text) < min_chars:
            continue
        if text in n or n in text:
            out.append(line)
    return out


def _boundary_y_extent(needle: str, all_lines: list,
                       prefer: str) -> tuple[float, float] | None:
    """Return (top_y, bottom_y) covering EVERY DI line whose content is
    a substring chunk of *needle*. ``prefer`` controls fallback when the
    multi-line search yields nothing: 'top' or 'bottom' picks the
    best-prefix-match line for that role.
    """
    matches = _find_lines_within_text(needle, all_lines)
    yranges = []
    for ln in matches:
        yr = _line_y_range(ln)
        if yr:
            yranges.append(yr)
    if yranges:
        return (min(y[0] for y in yranges), max(y[1] for y in yranges))
    # Fallback: best-prefix-overlap match.
    ln = _find_line_with_text(needle, all_lines)
    if ln is not None:
        return _line_y_range(ln)
    return None


def _line_y_range(line) -> tuple[float, float] | None:
    poly = getattr(line, "polygon", None)
    if not poly or len(poly) < 8:
        return None
    ys = poly[1::2]
    if not ys:
        return None
    return (min(ys), max(ys))


def _line_bbox(line) -> tuple[float, float, float, float] | None:
    poly = getattr(line, "polygon", None)
    if not poly or len(poly) < 8:
        return None
    xs = poly[0::2]
    ys = poly[1::2]
    return (min(xs), min(ys), max(xs), max(ys))


def _synth_clp_bbox_from_lines(cu_semantics: dict | None,
                               all_lines: list) -> tuple | None:
    """Build a CLP bbox by locating start_text/end_text in DI lines.

    Returns ``(x0, y0, x1, y1)`` enclosing every DI line that lies vertically
    between the matched start line and end line (inclusive). Used as a
    fallback when CU did not attach a boundingRegion to ``clp_block``.
    """
    sem = cu_semantics or {}
    start_text = sem.get("start_text") or sem.get("signal_word") or ""
    end_text = (sem.get("end_text")
                or sem.get("contact_url")
                or sem.get("contact_phone") or "")
    sy = _boundary_y_extent(start_text, all_lines, prefer="top") if start_text else None
    ey = _boundary_y_extent(end_text, all_lines, prefer="bottom") if end_text else None
    if not sy or not ey:
        return None
    top = min(sy[0], ey[0])
    bot = max(sy[1], ey[1])
    if bot <= top:
        return None

    # Restrict to the column defined by the start/end lines (CLP blocks are
    # printed in a single text column). Use the union x-range of every DI
    # line that matched the boundary text plus a small horizontal margin
    # as a *filter window* so we don't lose adjacent body lines that are
    # slightly indented or wider than the boundary lines. The margin is
    # intentionally NOT used for the final bbox — that bbox is the tight
    # union of the lines that pass the filter, so trailing whitespace on
    # the right is not included.
    col_lines = (_find_lines_within_text(start_text, all_lines)
                 + _find_lines_within_text(end_text, all_lines))
    col_bbs = [_line_bbox(ln) for ln in col_lines]
    col_bbs = [b for b in col_bbs if b]
    if col_bbs:
        col_x0 = min(b[0] for b in col_bbs)
        col_x1 = max(b[2] for b in col_bbs)
    else:
        # Last-resort: best single-line matches (legacy behaviour).
        s_line = _find_line_with_text(start_text, all_lines) if start_text else None
        e_line = _find_line_with_text(end_text, all_lines) if end_text else None
        s_bb = _line_bbox(s_line) if s_line else None
        e_bb = _line_bbox(e_line) if e_line else None
        if not s_bb or not e_bb:
            return None
        col_x0 = min(s_bb[0], e_bb[0])
        col_x1 = max(s_bb[2], e_bb[2])
    col_w = col_x1 - col_x0
    # Filter tolerance only — kept TIGHT so unrelated columns (e.g. a
    # neighbouring keyline / colour-spec box) don't get unioned in.
    # 10% of the column width with a small absolute floor is enough to
    # absorb minor indentation / wrap variation.
    margin = max(0.10 * col_w, 0.10)  # inches; filter tolerance only
    win_x0 = col_x0 - margin
    win_x1 = col_x1 + margin

    # Collect every line that intersects [top, bot] vertically AND overlaps
    # horizontally with the boundary column window.
    inside = []
    for ln in all_lines:
        bb = _line_bbox(ln)
        if not bb:
            continue
        lx0, ly0, lx1, ly1 = bb
        if ly1 < top or ly0 > bot:
            continue
        if lx1 < win_x0 or lx0 > win_x1:
            continue
        inside.append(bb)
    if not inside:
        return None
    # Tight union of the lines that survived the filter. This is what makes
    # the CLP box hug the right-most printed character, not the filter window.
    x0 = min(b[0] for b in inside)
    y0 = min(b[1] for b in inside)
    x1 = max(b[2] for b in inside)
    y1 = max(b[3] for b in inside)
    return (x0, y0, x1, y1)


def _validate_cu_clp(bbox: tuple | None, pages: list, all_lines: list,
                     cu_semantics: dict | None = None
                     ) -> tuple[bool, str, tuple | None, dict]:
    """Validate the CU CLP bounding region.

    Returns ``(ok, reason, adjusted_bbox, boundary_info)``.

    * ``adjusted_bbox`` may extend the original vertically to fully enclose
      the CU-reported start_text / end_text lines if CU clipped them by a
      small amount. ``None`` if validation fails.
    * ``boundary_info`` records what was matched for diagnostics.
    """
    info: dict = {}
    if bbox is None:
        return False, "no bounding region in CU result", None, info
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0:
        return False, "degenerate bounding region", None, info

    page = pages[0] if pages else None
    if page is None:
        return False, "no DI pages to validate against", None, info
    page_w = getattr(page, "width", 0) or 0
    page_h = getattr(page, "height", 0) or 0
    page_area = page_w * page_h
    if page_area > 0:
        ratio = ((x1 - x0) * (y1 - y0)) / page_area
        if ratio < 0.005 or ratio > 0.85:
            return (False,
                    f"region area ratio {ratio:.3f} outside [0.005, 0.85]",
                    None, info)

    # ---- Signal-word presence check (kept from v1) ----
    has_signal = False
    for line in all_lines:
        poly = getattr(line, "polygon", None)
        if not poly or len(poly) < 8:
            continue
        if not line_in_region(poly, bbox):
            continue
        if _CLP_SIGNAL_WORDS.search(getattr(line, "content", "") or ""):
            has_signal = True
            break
    if not has_signal:
        return (False, "no CLP signal word found inside CU region",
                None, info)

    # ---- Start/end boundary verification & snap-extension ----
    sem = cu_semantics or {}
    start_text = sem.get("start_text") or sem.get("signal_word") or ""
    end_text = (sem.get("end_text")
                or sem.get("contact_url")
                or sem.get("contact_phone")
                or "")

    height = y1 - y0
    # Tolerance for snap-extension: 8% of region height (handles minor clipping
    # without absorbing unrelated content).
    tol = max(0.02 * height, 0.02 * (page_h or height))
    new_y0, new_y1 = y0, y1

    start_extent = _boundary_y_extent(start_text, all_lines, prefer="top") if start_text else None
    if start_extent is not None:
        ly0, ly1 = start_extent
        inside = (ly0 >= y0 - tol and ly1 <= y1 + tol)
        info["start_matched"] = True
        info["start_y"] = round(ly0, 4)
        if not inside:
            return (False,
                    f"start_text {start_text!r} found at y=[{ly0:.3f},{ly1:.3f}] "
                    f"outside region [{y0:.3f},{y1:.3f}]",
                    None, info)
        # Snap top edge to fully include every wrapped boundary line.
        if ly0 < new_y0:
            info["start_extended_by"] = round(new_y0 - ly0, 4)
            new_y0 = ly0
    else:
        info["start_matched"] = False

    end_extent = _boundary_y_extent(end_text, all_lines, prefer="bottom") if end_text else None
    if end_extent is not None:
        ly0, ly1 = end_extent
        inside = (ly0 >= y0 - tol and ly1 <= y1 + tol)
        info["end_matched"] = True
        info["end_y"] = round(ly1, 4)
        if not inside:
            return (False,
                    f"end_text {end_text!r} found at y=[{ly0:.3f},{ly1:.3f}] "
                    f"outside region [{y0:.3f},{y1:.3f}]",
                    None, info)
        if ly1 > new_y1:
            info["end_extended_by"] = round(ly1 - new_y1, 4)
            new_y1 = ly1
    else:
        info["end_matched"] = False

    # If neither boundary text could be matched, fall back on signal-word
    # presence (already verified above) but flag low confidence.
    if not info.get("start_matched") and not info.get("end_matched"):
        info["boundary_confidence"] = "low"
    else:
        info["boundary_confidence"] = "high"

    adjusted = (x0, new_y0, x1, new_y1)
    return True, "", adjusted, info


# ---------------------------------------------------------------------------
# Hybrid orchestrator
# ---------------------------------------------------------------------------

def _di_analyze(image_path: Path):
    """Run DI prebuilt-layout + styleFont and return (pages, styles, content)."""
    endpoint = os.environ.get("AZURE_DI_ENDPOINT")
    if not endpoint:
        raise RuntimeError("AZURE_DI_ENDPOINT not set.")

    suffix = image_path.suffix.lower()
    is_pdf = suffix == ".pdf"
    content_type = "application/pdf" if is_pdf else "application/octet-stream"
    client = DocumentIntelligenceClient(endpoint=endpoint,
                                        credential=get_di_credential())
    with open(image_path, "rb") as f:
        poller = client.begin_analyze_document(
            model_id="prebuilt-layout",
            body=f,
            features=[DocumentAnalysisFeature.STYLE_FONT],
            content_type=content_type,
        )
    result = poller.result()
    return (result.pages or []), (result.styles or []), (result.content or "")


def _di_fallback(image_path: Path, reason: str,
                 capacity_l_override: float | None = None) -> dict:
    """Run the original DI-only pipeline and tag the report as a fallback."""
    print(f"[hybrid] DI fallback engaged: {reason}")
    report = analyse_artwork(str(image_path),
                             capacity_l_override=capacity_l_override)
    report["engine_used"] = "di-fallback"
    report["fallback_reason"] = reason
    report["region_source"] = "di-heuristic"
    report["dimensions_source"] = "di-heuristic"
    report["cu_semantics"] = {}
    dims = (report.get("dimensions") or {}).get("detected") or []
    print(f"[hybrid] DI fallback complete: {len(dims)} dim(s), all_passed={report.get('all_passed')}")
    return report


def analyse_artwork_hybrid(image_path: str,
                           capacity_l_override: float | None = None) -> dict:
    load_dotenv()
    path = Path(image_path)
    if not path.exists():
        print(f"ERROR: File not found: {path}")
        sys.exit(1)

    cu_endpoint = os.environ.get("AZURE_CU_ENDPOINT")
    force_di = os.environ.get("ARTWORK_FORCE_DI") in ("1", "true", "True")

    if force_di or not cu_endpoint:
        reason = "ARTWORK_FORCE_DI set" if force_di else "AZURE_CU_ENDPOINT not configured"
        print(f"[hybrid] {path.name}: short-circuit -> DI ({reason})")
        return _di_fallback(
            path, reason, capacity_l_override=capacity_l_override,
        )

    print(f"[hybrid] {path.name}: starting hybrid pipeline (CU + DI)")

    # ---- Always run DI: typography checks need styleFont. ----
    try:
        pages, styles, content = _di_analyze(path)
    except Exception as exc:  # noqa: BLE001 — surface DI failures
        print(f"ERROR: DI analyze failed: {exc}")
        sys.exit(1)

    # ---- Try CU; on any failure fall back to DI-only pipeline. ----
    try:
        cu_client.ensure_analyzer(cu_endpoint, CU_ANALYZER_ID,
                                  CU_ANALYZER_SCHEMA)
        cu_result = cu_client.analyze(cu_endpoint, CU_ANALYZER_ID,
                                      str(path))
    except Exception as exc:  # noqa: BLE001
        print(f"[hybrid] CU error -> falling back to DI: {exc}")
        return _di_fallback(path, f"CU error: {exc}",
                            capacity_l_override=capacity_l_override)

    all_lines: list = []
    for pg in pages:
        all_lines.extend(pg.lines or [])

    cu_bbox, cu_semantics = _cu_extract_clp(cu_result)
    sw = (cu_semantics or {}).get("signal_word")
    langs = (cu_semantics or {}).get("languages")
    st = (cu_semantics or {}).get("start_text")
    et = (cu_semantics or {}).get("end_text")
    print(f"[hybrid] CU semantics: signal_word={sw!r}, languages={langs!r}")
    print(f"[hybrid] CU CLP boundary: start={st!r} end={et!r}")
    bbox_source = "cu"
    if cu_bbox is None:
        synth = _synth_clp_bbox_from_lines(cu_semantics, all_lines)
        if synth:
            cu_bbox = synth
            bbox_source = "di-synth-from-cu-boundary"
            print(f"[hybrid] CU bbox missing; synthesised from DI lines "
                  f"using CU start/end text -> bbox={cu_bbox}")
    if cu_bbox:
        print(f"[hybrid] CU CLP bbox ({bbox_source}): "
              f"x=[{cu_bbox[0]:.3f},{cu_bbox[2]:.3f}] "
              f"y=[{cu_bbox[1]:.3f},{cu_bbox[3]:.3f}] "
              f"size={(cu_bbox[2]-cu_bbox[0]):.3f}x{(cu_bbox[3]-cu_bbox[1]):.3f}")
    else:
        print("[hybrid] CU returned no CLP bbox")
    ok, reason, adjusted_bbox, boundary_info = _validate_cu_clp(
        cu_bbox, pages, all_lines, cu_semantics)
    boundary_info["bbox_source"] = bbox_source
    if not ok:
        print(f"[hybrid] CU CLP failed sanity: {reason} -> falling back to DI")
        report = _di_fallback(path, f"CU CLP failed sanity: {reason}",
                              capacity_l_override=capacity_l_override)
        report["cu_semantics"] = cu_semantics
        report["cu_boundary_info"] = boundary_info
        return report
    print(f"[hybrid] CU CLP region accepted (sanity OK, "
          f"boundary_confidence={boundary_info.get('boundary_confidence')}, "
          f"start_matched={boundary_info.get('start_matched')}, "
          f"end_matched={boundary_info.get('end_matched')})")
    if adjusted_bbox != cu_bbox:
        ext_top = boundary_info.get("start_extended_by", 0)
        ext_bot = boundary_info.get("end_extended_by", 0)
        print(f"[hybrid] CU CLP bbox snap-extended (top+={ext_top}, bottom+={ext_bot})")

    region = adjusted_bbox  # (x0, y0, x1, y1)
    region_corners = [
        (region[0], region[1]),
        (region[2], region[1]),
        (region[2], region[3]),
        (region[0], region[3]),
    ]

    # ---- Dimensions: prefer CU, fall back to DI heuristic. ----
    cu_dims = _cu_extract_dimensions(cu_result)
    if cu_dims:
        detected_dims = cu_dims
        dimensions_source = "cu"
        summary = [f"{d['direction'][:1]}={d['value_mm']}mm" for d in cu_dims]
        print(f"[hybrid] CU dimensions: {len(cu_dims)} -> {summary}")
    else:
        di_dims_in = extract_dimensions(pages, clp_region=region)
        di_dims_global = extract_dimensions(pages, clp_region=None)
        detected_dims = di_dims_in or di_dims_global
        dimensions_source = "di-heuristic"
        print(f"[hybrid] CU dims empty -> DI heuristic: "
              f"in_region={len(di_dims_in)}, global={len(di_dims_global)}, "
              f"used={len(detected_dims)}")
    h_dims = [d for d in detected_dims if d["direction"] == "horizontal"]
    v_dims = [d for d in detected_dims if d["direction"] == "vertical"]

    # ---- Calibration (mirrors analyse_artwork). ----
    suffix = path.suffix.lower()
    is_pdf = suffix == ".pdf"
    px_per_mm = 0.0
    mm_per_inch_actual = 25.4
    is_scanned = False
    rendered_path: str | None = None
    if is_pdf:
        is_scanned = _is_scanned_pdf(str(path))
        # Render once and reuse for calibration AND artwork-bbox detection.
        rendered_path = _render_pdf_page(str(path))
        if is_scanned:
            try:
                h_cal = max((d["value_mm"] for d in h_dims), default=160)
                v_cal = max((d["value_mm"] for d in v_dims), default=230)
                rendered_scale = calibrate_from_arrows(rendered_path,
                                                      h_mm=h_cal, v_mm=v_cal)
                if rendered_scale > 0:
                    mm_per_inch_actual = _RENDER_DPI / rendered_scale
            except Exception as exc:  # noqa: BLE001
                print(f"[hybrid] calibration warning: {exc}")
    else:
        px_per_mm = calibrate_from_arrows(str(path))

    # ---- Artwork bbox (back panel — bracketing the CLP block). ----
    artwork_bbox_pixels = None
    try:
        if is_pdf and rendered_path:
            clp_region_px = (
                region[0] * _RENDER_DPI,
                region[1] * _RENDER_DPI,
                region[2] * _RENDER_DPI,
                region[3] * _RENDER_DPI,
            )
            artwork_bbox_pixels = detect_artwork_bbox_pixels(
                rendered_path, clp_region_px=clp_region_px)
            if artwork_bbox_pixels is None:
                artwork_bbox_pixels = artwork_bbox_from_dimensions(
                    rendered_path, region, detected_dims, pages)
                if artwork_bbox_pixels is not None:
                    print("[hybrid] artwork bbox: pixel detection failed -> "
                          "derived from dimension arrows")
        elif not is_pdf:
            artwork_bbox_pixels = detect_artwork_bbox_pixels(
                str(path), clp_region_px=region)
    except Exception as exc:  # noqa: BLE001
        print(f"[hybrid] artwork bbox detection warning: {exc}")

    # We're done with the rendered PDF.
    if rendered_path and os.path.exists(rendered_path):
        try:
            os.unlink(rendered_path)
        except OSError:
            pass

    # ---- Run the four pass/fail checks against the CU region. ----
    color_violations = check_text_colors(styles, content, all_lines, region)
    line_units = "inches" if is_pdf else "pixels"
    spacing_violations = check_line_spacing(pages, region, px_per_mm,
                                            units=line_units,
                                            mm_per_inch=mm_per_inch_actual)
    font_result = check_single_font(styles, content, all_lines, region)

    # Top-font / serif derivations (mirrors analyse_artwork).
    TOP_FONT_THRESHOLD = 75.0
    SERIF_THRESHOLD = 1.0
    bd = font_result.get("category_breakdown", [])
    top_font_name = "unknown"
    top_font_pct = 0.0
    if bd and bd[0].get("font_details"):
        top_font_name = bd[0]["font_details"][0]["font"]
        top_font_pct = bd[0]["font_details"][0]["weighted_pct"]
    check3_passed = top_font_pct >= TOP_FONT_THRESHOLD
    serif_entries = [cb for cb in bd if cb["category"] == "serif"]
    serif_total_pct = sum(s["weighted_pct"] for s in serif_entries)
    check4_passed = serif_total_pct < SERIF_THRESHOLD
    all_fonts = set()
    for cb in bd:
        if cb["category"] != "unknown":
            all_fonts.update(cb.get("all_primary_fonts", []))

    # ---- Check 5: CLP label minimum area (mirrors analyse_artwork) ----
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

    # ---- Build the report ----
    page0 = pages[0] if pages else None
    page_info = None
    if page0 is not None:
        page_info = {
            "width": page0.width,
            "height": page0.height,
            "unit": getattr(page0, "unit", None) or "pixel",
        }

    region_info = {
        "x_min": round(region[0], 3),
        "y_min": round(region[1], 3),
        "x_max": round(region[2], 3),
        "y_max": round(region[3], 3),
        "description": "CLP/GHS regulatory safety text block",
        "corners": [[round(x, 3), round(y, 3)] for (x, y) in region_corners],
    }
    if is_pdf:
        region_info["width_mm"] = round((region[2] - region[0]) * mm_per_inch_actual, 1)
        region_info["height_mm"] = round((region[3] - region[1]) * mm_per_inch_actual, 1)
    elif px_per_mm > 0:
        region_info["width_mm"] = round((region[2] - region[0]) / px_per_mm, 1)
        region_info["height_mm"] = round((region[3] - region[1]) / px_per_mm, 1)

    dimensions_info = {
        "detected": [
            {
                "value_mm": d["value_mm"],
                "direction": d["direction"],
                "text": d.get("text"),
                "panel": d.get("panel"),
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

    all_pass = (len(color_violations) == 0
                and len(spacing_violations) == 0
                and check3_passed
                and check4_passed
                and check5_passed)

    # ---- Convert artwork bbox (pixels) into page coordinate space ----
    artwork_bbox_info = None
    if artwork_bbox_pixels is not None:
        ax0, ay0, ax1, ay1 = artwork_bbox_pixels
        scale = (1.0 / _RENDER_DPI) if is_pdf else 1.0
        artwork_bbox_info = {
            "x_min": round(ax0 * scale, 3),
            "y_min": round(ay0 * scale, 3),
            "x_max": round(ax1 * scale, 3),
            "y_max": round(ay1 * scale, 3),
            "description": "Full artwork (bounded by dimension arrows)",
        }
        if is_pdf:
            artwork_bbox_info["width_mm"] = round(
                (ax1 - ax0) * scale * mm_per_inch_actual, 1)
            artwork_bbox_info["height_mm"] = round(
                (ay1 - ay0) * scale * mm_per_inch_actual, 1)
        elif px_per_mm > 0:
            artwork_bbox_info["width_mm"] = round((ax1 - ax0) / px_per_mm, 1)
            artwork_bbox_info["height_mm"] = round((ay1 - ay0) / px_per_mm, 1)

    report = {
        "file": str(path),
        "engine_used": "hybrid",
        "region_source": "cu",
        "dimensions_source": dimensions_source,
        "cu_semantics": cu_semantics,
        "cu_boundary_info": boundary_info,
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
                "font_breakdown": bd,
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

    report_path = path.with_suffix(".check_report_hybrid.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[hybrid] {path.name}: engine=hybrid region=cu dims={dimensions_source} "
          f"({len(h_dims)}h/{len(v_dims)}v) all_passed={all_pass}")
    print(f"Hybrid report saved to: {report_path}")
    return report


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "artwork-images/perwoll.png"
    cap_override = float(sys.argv[2]) if len(sys.argv) > 2 else None
    analyse_artwork_hybrid(target, capacity_l_override=cap_override)
