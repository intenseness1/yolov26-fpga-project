from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils import ASSETS


def main():
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    checkpoint = output_dir / "yolo26n-seg.pt"
    model = YOLO(str(checkpoint))

    result = model.predict(
        source=str(ASSETS / "bus.jpg"),
        device="cpu",
        imgsz=320,
        rect=False,
    )[0]

    prediction_path = output_dir / "bus_predictions.jpg"
    result.save(filename=str(prediction_path))
    print(f"Saved predictions to {prediction_path}")


if __name__ == "__main__":
    main()