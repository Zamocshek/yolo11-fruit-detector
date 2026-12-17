"""Run the fine-tuned detector in a small local Flask app."""

import io
import os
from pathlib import Path
from threading import Lock
from uuid import uuid4

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, url_for
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
RUN_WEIGHTS = ROOT / "runs/detect/yolo11n_fruit_detector/weights/best.pt"
DEFAULT_WEIGHTS = ROOT / "weights/best.pt"
LABELS = {"apple": "Яблуко", "pear": "Груша"}


def create_app(model_path=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
    weights = Path(model_path or os.environ.get("YOLO_MODEL", DEFAULT_WEIGHTS if DEFAULT_WEIGHTS.exists() else RUN_WEIGHTS))
    if not weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    model = YOLO(weights)
    model_lock = Lock()

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Файл перевищує 12 МБ."), 413

    @app.post("/")
    def detect():
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            return jsonify(error="Оберіть фото для перевірки."), 400
        try:
            with Image.open(io.BytesIO(upload.read())) as photo:
                if photo.format not in {"JPEG", "PNG", "WEBP"} or photo.width * photo.height > 25_000_000:
                    return jsonify(error="Оберіть JPG, PNG або WebP до 25 мегапікселів."), 400
                image = ImageOps.exif_transpose(photo).convert("RGB")
                image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            return jsonify(error="Файл не вдалося прочитати як зображення."), 400

        source = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        with model_lock:
            result = model.predict(source=source, imgsz=448, conf=0.25, device="cpu", verbose=False)[0]
            overlay = result.plot()
        detections = []
        for box in result.boxes:
            class_name = result.names[int(box.cls.item())]
            detections.append({"class": class_name, "name": LABELS[class_name], "score": round(float(box.conf.item()), 4)})

        directory = Path(app.static_folder) / "results"
        directory.mkdir(exist_ok=True)
        name = f"{uuid4().hex}.jpg"
        encoded, buffer = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not encoded:
            return jsonify(error="Не вдалося зберегти результат."), 500
        (directory / name).write_bytes(buffer.tobytes())
        return jsonify(image_url=url_for("static", filename=f"results/{name}"), detections=detections)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("FRUIT_PORT", "5000")))
