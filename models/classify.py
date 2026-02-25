from PIL import Image
from schemas.disaster import PredictionResult
from config.settings import settings


class BaseDetector:
    def __init__(self, model_path: str, labels: list[str]):
        self.model_path = model_path
        self.labels = labels
        self.model = None

    def predict(self, image: Image.Image) -> PredictionResult:
        raise NotImplementedError("Subclasses must implement predict()")


class ClassificationDetector(BaseDetector):
    def __init__(self, model_path: str, labels: list[str]):
        super().__init__(model_path, labels)
        self._load_model()

    def _load_model(self):
        from ultralytics import YOLO
        self.model = YOLO(self.model_path)

    def predict(self, image: Image.Image) -> PredictionResult:
        results = self.model(image, verbose=False)[0]
        
        probs = results.probs
        class_id = probs.top1
        confidence = float(probs.top1conf)
        class_name = self.model.names[class_id]

        detected = not class_name.lower().startswith("no")

        return PredictionResult(
            detected=detected,
            confidence=round(confidence, 3),
            label=class_name
        )


FLOOD_LABELS = ["flood", "noflood"]
FIRE_LABELS = ["buildingfire", "controlledfire", "vehiclefire", "campfire", "nofire"]
ACCIDENT_LABELS = ["accident", "noaccident"]

MODEL_CONFIG = {
    "FL": (settings.flood_model_path, FLOOD_LABELS),
    "FR": (settings.fire_model_path, FIRE_LABELS),
    "AC": (settings.accident_model_path, ACCIDENT_LABELS),
}


def get_detector(disaster_type: str) -> BaseDetector:
    if disaster_type not in MODEL_CONFIG:
        raise ValueError(f"Unknown disaster type: {disaster_type}")

    model_path, labels = MODEL_CONFIG[disaster_type]

    return ClassificationDetector(
        model_path=model_path,
        labels=labels
    )