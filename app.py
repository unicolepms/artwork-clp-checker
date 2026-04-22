"""Flask app – artwork CLP check viewer."""

import os
import tempfile
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory

from check_artwork import analyse_artwork

app = Flask(__name__, static_folder="static")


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

    # Save to a temp file, run analysis, clean up
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        f.save(tmp)
        tmp_path = tmp.name

    try:
        report = analyse_artwork(tmp_path)
        report["file"] = f.filename  # use original name
        return jsonify(report)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
