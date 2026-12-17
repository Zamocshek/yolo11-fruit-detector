"""Fine-tune YOLO11n on the apple / pear detection dataset."""

import argparse
import os
import tempfile
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def roboflow_yaml():
    from roboflow import Roboflow

    settings = ["ROBOFLOW_API_KEY", "ROBOFLOW_WORKSPACE", "ROBOFLOW_PROJECT", "ROBOFLOW_VERSION"]
    missing = [setting for setting in settings if not os.environ.get(setting)]
    if missing:
        raise ValueError(f"Set these environment variables: {', '.join(missing)}")
    api_key, workspace, project, version = (os.environ[setting] for setting in settings)
    client = Roboflow(api_key=api_key)
    export = client.workspace(workspace).project(project).version(int(version))
    return Path(export.download("yolov8", location=str(ROOT / "roboflow-dataset")).location) / "data.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--data", type=Path, default=ROOT / "dataset/data.yaml")
    inputs.add_argument("--roboflow", action="store_true", help="Download a Roboflow YOLOv8 export.")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    source = (roboflow_yaml() if args.roboflow else args.data).resolve()
    config = yaml.safe_load(source.read_text(encoding="utf-8-sig"))
    if isinstance(config["names"], list):
        names = config["names"]
    else:
        names = list(config["names"].values())
    if set(names) != {"apple", "pear"} or len(names) != 2:
        raise ValueError(f"Expected apple and pear, received {names}")
    config["path"] = str((source.parent / config.get("path", ".")).resolve())
    with tempfile.TemporaryDirectory(prefix="fruit-yolo-") as temporary:
        resolved = Path(temporary) / "data.yaml"
        resolved.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        model = YOLO(args.weights)
        model.train(
            data=str(resolved), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=args.device, workers=0, seed=23, deterministic=True, amp=False,
            project=str(ROOT / "runs/detect"), name="yolo11n_fruit_detector", close_mosaic=8,
            degrees=8.0, patience=12, plots=True,
        )
        print(f"BEST_WEIGHTS={model.trainer.best}", flush=True)


if __name__ == "__main__":
    main()
