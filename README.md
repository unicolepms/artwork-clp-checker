# Artwork CLP Text Formatting Checker

Automated compliance checker for CLP/GHS regulatory text on product artwork (labels, proof sheets). Uses **Azure Document Intelligence** to extract text, fonts, colours, and layout, then evaluates four formatting requirements mandated by [EU CLP Regulation (EC) No 1272/2008](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32008R1272).

---

## Checks Performed

| # | Check | Rule | Pass Condition |
|---|-------|------|-----------------|
| 1 | Black on white | Text must be printed in black on a white background | All text colour ≤ RGB(60,60,60); all background colour ≥ RGB(200,200,200) |
| 2 | Line spacing ≥ 120% | Line spacing must be at least 120% of the font size | Both top-to-top and baseline-to-baseline ratios reported; top-to-top ratio ≥ 1.20 for pass |
| 3 | Single font family | A single font family must be used throughout | Top (most-used) font accounts for ≥ 75% of weighted character evidence |
| 4 | No serif fonts | Text must not use serif typefaces | Serif fonts account for < 1% of weighted character evidence |

---

## Architecture

```
┌──────────────┐      POST /analyse       ┌──────────────┐
│  Browser UI  │  ──────────────────────►  │   app.py     │
│  index.html  │  ◄──────────────────────  │   (Flask)    │
└──────────────┘      JSON report          └──────┬───────┘
                                                  │
                                                  ▼
                                          ┌───────────────┐
                                          │check_artwork.py│
                                          │  analyse_artwork()│
                                          └───────┬───────┘
                                                  │
                              ┌────────────────────┼────────────────────┐
                              ▼                    ▼                    ▼
                     Azure Document       PyMuPDF (fitz)        NumPy / Pillow
                     Intelligence         scanned-PDF           dimension arrow
                     prebuilt-layout       detection &           calibration
                     + styleFont           rendering
```

### Files

| File | Purpose |
|------|---------|
| `check_artwork.py` | Core analysis engine — calibration, CLP block detection, all four checks, JSON report generation |
| `app.py` | Flask web server — file upload endpoint, serves the frontend |
| `static/index.html` | Single-page frontend — drag-and-drop upload, results display with per-check detail tables |
| `.env` | Azure DI credentials (`AZURE_DI_ENDPOINT`, `AZURE_DI_KEY`) |
| `requirements.txt` | Python dependencies |

---

## Setup

### Prerequisites

- Python 3.10+
- Azure Document Intelligence resource (S0 tier or higher for `styleFont` feature)

### Install

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
pip install flask python-dotenv numpy Pillow pymupdf
```

### Configure

Create a `.env` file:

```
AZURE_DI_ENDPOINT=https://<your-resource>.cognitiveservices.azure.com/
AZURE_DI_KEY=<your-key>
```

### Run

```bash
python app.py
# Opens at http://127.0.0.1:5000
```

Or run from the command line on a single file:

```bash
python check_artwork.py artwork-images/perwoll.png
```

---

## Supported Input Formats

| Format | Coordinate Unit | Calibration Method |
|--------|----------------|--------------------|
| **PNG / JPG / TIFF / BMP** (raster image) | Pixels | Dimension arrows in image margins |
| **Native PDF** (vector text) | Inches (from DI) | Fixed: 1 inch = 25.4 mm |
| **Scanned PDF** (image-based, no text layer) | Inches (from DI) | Dimension arrows in rendered page |

### How file type is detected

1. File extension determines PDF vs image.
2. For PDFs, **PyMuPDF** opens the first page and checks:
   - Does it contain embedded images? (`page.get_images()`)
   - Does it contain fewer than 100 characters of native text? (`page.get_text()`)
   - If both → **scanned PDF**. Otherwise → **native PDF**.

---

## How Each Step Works

### 1. Dimension Arrow Calibration

Artwork proof sheets typically have dimension arrows in the margins indicating the physical size (e.g. 160 mm × 230 mm). These are used to establish a **pixels-to-millimetres** scale factor, which is essential for converting bounding-box coordinates into real-world measurements.

**Algorithm (`calibrate_from_arrows`)**:

1. Load the image and convert to grayscale.
2. Scan the **top 50 pixel rows** for the longest contiguous run of dark pixels (brightness < 150). This finds the horizontal dimension arrow.
3. Scan the **left 50 pixel columns** for the longest contiguous dark run. This finds the vertical dimension arrow.
4. Each arrow span must be at least 20% of the image dimension and at least 400 px to qualify.
5. Compute `px/mm = arrow_length_px / known_mm` for each detected arrow.
6. Average the horizontal and vertical scales to get the final `px_per_mm`.

**Per file type**:

| Type | Calibration |
|------|-------------|
| **Image** | `calibrate_from_arrows()` run directly on the image file |
| **Native PDF** | No arrow calibration needed — DI returns inches; `1 inch = 25.4 mm` |
| **Scanned PDF** | PDF page rendered to PNG at 300 DPI via PyMuPDF → `calibrate_from_arrows()` on the rendered image → `mm_per_inch = 300 / px_per_mm` gives the real-world scale |

### 2. Azure Document Intelligence Analysis

The file is submitted to Azure DI's **`prebuilt-layout`** model with the **`styleFont`** add-on feature enabled. This returns:

- **`pages[].lines[]`** — each OCR line with an 8-point bounding polygon and text content
- **`styles[]`** — font style spans covering the document content, including:
  - `similar_font_family` — visually similar font name (e.g. "Arial", "Georgia")
  - `font_style` — italic / normal
  - `font_weight` — bold / normal
  - `color` — text foreground colour as `#RRGGBB`
  - `background_color` — text background colour as `#RRGGBB`
  - `confidence` — 0.0–1.0 reliability score
  - `spans[]` — character offset + length into the full document content string

**Coordinate systems**:
- Images → coordinates in **pixels**
- PDFs (native and scanned) → coordinates in **inches**

### 3. Dimension Extraction from OCR

Dimension annotations printed near the arrows (e.g. "160 mm", "195. mm", "138,7") are extracted from OCR lines using regex patterns:

- `^\d+\.?\s*mm$` — matches "160 mm", "89. mm"
- `^\d+,\d+$` — matches European decimals like "138,7" (= 138.7 mm)

Values below 50 mm are discarded. Direction (horizontal/vertical) is classified by the bounding box aspect ratio. When a CLP block is found, only dimensions on the same half of the page (the backside) are reported.

### 4. CLP Block Detection

The checker focuses only on the **CLP/GHS regulatory safety text block** — not the entire label. This block contains signal words, hazard/precautionary statements, emergency contacts, etc.

**Detection algorithm (`find_clp_block`)**:

1. **Find anchor**: Look for a `"!"` character (GHS hazard pictogram exclamation mark). If not found, fall back to the first CLP signal word (multilingual: Danger, Warning, Varování, Achtung, Peligro, etc. in 11 languages).
2. **Collect nearby lines**: Gather all OCR lines in the same column (within configurable horizontal offsets).
3. **Extend contiguously**: From the anchor, extend upward and downward while consecutive lines have gaps smaller than a threshold (30 px for images, 0.25 inches for PDFs).
4. **Trim top**: Cut to the first line containing a CLP signal word. Include a preceding language-prefix line (e.g. "CZ:") if present.
5. **Trim bottom**: Cut before the first post-CLP marker (composition, ingredients, dosage keywords).
6. **Return bounding box**: `(x_min, y_min, x_max, y_max)` in the page's native coordinate unit.

If no CLP block is found, the entire page is checked (with a warning).

### 5. Check 1 — Black Text on White Background

For each `style` span that has a `color` or `background_color` attribute:

- **Text colour**: Must be "near black" — all RGB channels ≤ 60.
- **Background colour**: Must be "near white" — all RGB channels ≥ 200.

Violations include the hex colour, a text snippet, and the bounding box location.

### 6. Check 2 — Line Spacing ≥ 120% of Font Size

#### How font size is estimated

Azure Document Intelligence does **not** return a `font_size` field. Font size is estimated from the **bounding polygon height** of each OCR line:

```
height = average(|y_bottom_left - y_top_left|, |y_bottom_right - y_top_right|)
```

This height includes ascenders and descenders. To convert to typographic points:

```
height_mm = height_raw × mm_per_unit
height_pt = height_mm / 0.3528          (1 pt = 0.3528 mm)
```

Where `mm_per_unit` depends on the file type (see calibration above).

#### Line spacing calculation

For each pair of consecutive lines (sorted by vertical position, within the CLP block):

**Top-to-top ratio** (primary metric):
```
gap = top_y(line_below) − top_y(line_above)
avg_height = (height(line_above) + height(line_below)) / 2
ratio = gap / avg_height
```

**Baseline-to-baseline ratio** (supplementary metric):
```
baseline_y = top_y + height × (1 − DESCENDER_RATIO)
baseline_gap = baseline_y(line_below) − baseline_y(line_above)
baseline_ratio = baseline_gap / avg_height
```

Where `DESCENDER_RATIO = 0.20` (descenders occupy ~20% of the total bounding box height, so the baseline sits at ~80% from the top).

- **Pass condition**: `ratio ≥ 1.20`
- Line pairs with `ratio > 3.0` are skipped (different text blocks, not consecutive lines).
- Dimension annotations (e.g. "195. mm") are excluded from spacing analysis.

Both the top-to-top and baseline-to-baseline measurements are reported in the output for comparison. The CLP regulation formally requires baseline-to-baseline ≥ 1.2 × font size; the top-to-top proxy is slightly stricter.

### 7. Check 3 — Single Font Family

Font detections from Document Intelligence are:

1. **Filtered**: Confidence < 0.4 or character count < 2 → discarded. Symbol-only spans (no alphabetic characters) → discarded.
2. **Categorised**: Each font is mapped to a broad category — `sans-serif`, `serif`, or `monospace` — via a lookup table of known fonts.
3. **Weighted**: Each span contributes `confidence × character_count` to its category.
4. **Ranked**: Categories are sorted by total weighted evidence. The top font within the dominant category is identified.

**Pass condition**: The single most-used font accounts for ≥ **75%** of total weighted evidence (`TOP_FONT_THRESHOLD`).

Known font mappings:

| Category | Fonts |
|----------|-------|
| Sans-serif | Tahoma, Arial, Helvetica, Segoe UI, Calibri, Verdana |
| Serif | Georgia, Times New Roman, Baskerville, Palatino, Garamond |
| Monospace | Courier New, Consolas |

### 8. Check 4 — No Serif Fonts

Uses the same font categorisation from Check 3. Sums the weighted percentage of all `serif`-category fonts.

**Pass condition**: Total serif share < **1%** (`SERIF_THRESHOLD`). This tolerance accommodates occasional OCR misidentification of sans-serif text as serif.

---

## Output

### JSON Report

A JSON report is saved alongside the input file (e.g. `perwoll.check_report.json`) and returned by the `/analyse` API endpoint. Structure:

```json
{
  "file": "perwoll.png",
  "dimensions": {
    "detected": [{"value_mm": 160, "direction": "horizontal", "text": "160 mm"}],
    "px_per_mm": 5.313,
    "mm_per_px": 0.1882
  },
  "region_of_interest": {
    "x_min": 100, "y_min": 200, "x_max": 800, "y_max": 1100,
    "width_mm": 131.7, "height_mm": 169.4,
    "description": "CLP/GHS regulatory safety text block"
  },
  "checks": {
    "black_on_white":       { "passed": true, "violation_count": 0, "violations": [] },
    "line_spacing_120pct":  { "passed": false, "violation_count": 5, "violations": [...] },
    "single_font_family":   { "passed": true, "top_font": "Arial", "top_font_pct": 76.7 },
    "no_serif_fonts":       { "passed": true, "serif_total_pct": 0.5 }
  },
  "all_passed": false
}
```

### Web UI

The frontend at `http://127.0.0.1:5000` provides:

- Drag-and-drop file upload
- Dimensions display (backside measurements)
- Summary bar with pass/fail badges
- Per-check detail tables:
  - Check 1: Colour violations with swatches and bounding boxes
  - Check 2: Spacing violations with top-to-top ratio, baseline ratio, gap in mm, font size estimate
  - Check 3: Font breakdown with percentage bar and per-font table
  - Check 4: Serif share vs threshold, serif violation examples

---

## Configuration Constants

| Constant | Value | Location | Description |
|----------|-------|----------|-------------|
| `MIN_FONT_CONFIDENCE` | 0.4 | check_artwork.py | Minimum DI confidence to count a font detection |
| `MIN_FONT_CHARS` | 2 | check_artwork.py | Minimum characters for a font span to be meaningful |
| `TOP_FONT_THRESHOLD` | 75.0% | check_artwork.py | Required share for the dominant font (Check 3 pass) |
| `SERIF_THRESHOLD` | 1.0% | check_artwork.py | Maximum allowed serif share (Check 4 pass) |
| `DESCENDER_RATIO` | 0.20 | check_artwork.py | Estimated descender portion of bounding box height |
| `_RENDER_DPI` | 300 | check_artwork.py | DPI for rendering scanned PDFs to images |
| Near-black threshold | RGB ≤ 60 | `is_near_black()` | Colour tolerance for "black" text |
| Near-white threshold | RGB ≥ 200 | `is_near_white()` | Colour tolerance for "white" background |

---

## Limitations

- **Font size is estimated**, not read from metadata. DI's `prebuilt-layout` model does not return a `font_size` field; sizes are derived from bounding polygon heights.
- **Baseline position is approximated** using a fixed descender ratio (20%). Actual descender depth varies by font and language.
- **Font identification is visual**. DI's `similarFontFamily` is a visual match, not embedded font metadata. Confidence can be low for small text or unusual typefaces.
- **Colour detection** may flag borderline colours (dark grey, off-white) that appear acceptable in print.
- **CLP block detection** relies on signal words and the "!" pictogram. Labels with non-standard layouts may not be detected correctly.
- **Dimension arrow detection** requires dark arrows in the top/left margins spanning ≥ 20% of the image. Non-standard proof sheet layouts may not calibrate.
