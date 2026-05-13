"""Flask app – artwork CLP check viewer."""

import base64
import os
import tempfile
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory

from check_artwork import _RENDER_DPI, _render_pdf_page, analyse_artwork
from check_artwork_hybrid import analyse_artwork_hybrid

app = Flask(__name__, static_folder="static")


def _encode_preview(path: str, suffix: str) -> tuple[str | None, int | None]:
    """Return (data_url, dpi) for a preview image of page 1."""
    if suffix == ".pdf":
        rendered = _render_pdf_page(path)
        try:
            with open(rendered, "rb") as fh:
                data = fh.read()
        finally:
            os.unlink(rendered)
        return (
            "data:image/png;base64," + base64.b64encode(data).decode("ascii"),
            _RENDER_DPI,
        )
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".tiff": "image/tiff",
        ".bmp": "image/bmp",
    }.get(suffix, "application/octet-stream")
    with open(path, "rb") as fh:
        data = fh.read()
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii"), None


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/analyse", methods=["POST"])
def analyse():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400

    suffix = Path(f.filename).suffix.lower()
    if suffix not in (".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"):
        return jsonify({"error": f"Unsupported file type: {suffix}"}), 400

    # Optional package capacity (litres). Falls back to OCR auto-detection.
    capacity_l_override: float | None = None
    raw_cap = (request.form.get("capacity_l") or "").strip().replace(",", ".")
    if raw_cap:
        try:
            val = float(raw_cap)
            if val > 0:
                capacity_l_override = val
        except ValueError:
            pass

    # Save to a temp file, run analysis, clean up
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        f.save(tmp)
        tmp_path = tmp.name

    try:
        engine = (request.args.get("engine") or "hybrid").lower()
        if engine == "di":
            report = analyse_artwork(
                tmp_path, capacity_l_override=capacity_l_override)
        else:
            report = analyse_artwork_hybrid(
                tmp_path, capacity_l_override=capacity_l_override)
        report["file"] = f.filename  # use original name
        data_url, dpi = _encode_preview(tmp_path, suffix)
        report["image_data_url"] = data_url
        report["image_dpi"] = dpi
        return jsonify(report)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
