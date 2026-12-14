from pathlib import Path
from ultralytics import YOLO
import onnx


def main():
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    model = YOLO("yolov8n.pt")
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=640,
            opset=17,
            simplify=True,
            dynamic=False,
        )
    )

    onnx_model = onnx.load(str(exported_path))
    onnx.checker.check_model(onnx_model)

    target = models_dir / "yolov8n.onnx"
    exported_path.replace(target)
    print(f"Exported & verified: {target}")


if __name__ == "__main__":
    main()