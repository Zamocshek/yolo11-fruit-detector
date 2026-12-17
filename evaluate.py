"""Evaluate the saved checkpoint on the isolated test split and record web results."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import yaml
from ultralytics import YOLO

from app import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    root = args.dataset.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    config["path"] = str(root)
    data = args.output / "resolved-test.yaml"
    data.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    model = YOLO(args.weights)
    metrics = model.val(data=str(data.resolve()), split="test", imgsz=args.imgsz, workers=0,
                        device=args.device, plots=False, verbose=False)
    client = create_app(args.weights).test_client()
    assert client.get("/").status_code == 200
    assert client.post("/", data={}).status_code == 400
    outputs = []
    for path in sorted((root / "images/test").glob("*.jpg")):
        classes = Counter(int(line.split()[0]) for line in (root / "labels/test" / (path.stem + ".txt")).read_text().splitlines())
        expected = {config["names"][key]: value for key, value in classes.items()}
        with path.open("rb") as file:
            response = client.post("/", data={"image": (file, path.name)})
        if response.status_code != 200:
            raise RuntimeError(f"{path.name}: {response.get_json()}")
        payload = response.get_json()
        with client.get(payload["image_url"]) as image_response:
            assert image_response.status_code == 200
            (args.output / f"detected-{path.name}").write_bytes(image_response.data)
        outputs.append({"file": path.name, "expected": expected, "detections": payload["detections"]})
    table = [{"class": metrics.names[class_id], "precision": float(metrics.box.p[index]),
              "recall": float(metrics.box.r[index]), "mAP50": float(metrics.box.ap50[index]),
              "mAP50_95": float(metrics.box.ap[index])} for index, class_id in enumerate(metrics.box.ap_class_index)]
    report = {"test_images": len(outputs), "metrics": {key: float(value) for key, value in metrics.results_dict.items()},
              "classes": table, "web_test": outputs}
    (args.output / "test-results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (args.output / "test-detections.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "expected", "detected"])
        for row in outputs:
            writer.writerow([row["file"], str(row["expected"]), str(dict(Counter(item["class"] for item in row["detections"])))])
    print(json.dumps({"images": len(outputs), "metrics": report["metrics"], "classes": table}, indent=2))


if __name__ == "__main__":
    main()
