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


# class HybridFloodDetector(BaseDetector):
#     def __init__(self, classify_path: str, detect_path: str, labels: list[str], min_detect_conf: float = 0.25):
#         super().__init__(classify_path, labels)
#         self.detect_path = detect_path
#         self.min_detect_conf = min_detect_conf
#         self.classify_model = None
#         self.detect_model = None
#         self._load_model()

#     def _load_model(self):
#         from ultralytics import YOLO
#         self.classify_model = YOLO(self.model_path)
#         self.detect_model = YOLO(self.detect_path)

#     def predict(self, image: Image.Image) -> PredictionResult:
#         classify_results = self.classify_model(image, verbose=False)[0]
        
#         probs = classify_results.probs
#         class_id = probs.top1
#         classify_confidence = float(probs.top1conf)
#         class_name = self.classify_model.names[class_id]

#         is_disaster = not class_name.lower().startswith("no")

#         if not is_disaster:
#             return PredictionResult(
#                 detected=False,
#                 confidence=round(classify_confidence, 3),
#                 label=class_name
#             )

#         detect_results = self.detect_model(image, conf=0.25, verbose=False)[0]
#         boxes = detect_results.boxes

#         if len(boxes) == 0:
#             return PredictionResult(
#                 detected=False,
#                 confidence=round(classify_confidence, 3),
#                 label=f"{class_name}_no_objects"
#             )

#         valid_boxes = [box for box in boxes if float(box.conf[0]) >= self.min_detect_conf]

#         if len(valid_boxes) == 0:
#             return PredictionResult(
#                 detected=False,
#                 confidence=round(classify_confidence, 3),
#                 label=f"{class_name}_low_detection"
#             )

#         best_box = max(valid_boxes, key=lambda b: float(b.conf[0]))
#         detect_confidence = float(best_box.conf[0])
#         combined_confidence = (classify_confidence + detect_confidence) / 2

#         return PredictionResult(
#             detected=True,
#             confidence=round(combined_confidence, 3),
#             label=class_name
#         )


class HybridFireDetector(BaseDetector):
    def __init__(self, classify_path: str, detect_path: str, labels: list[str], min_detect_conf: float = 0.4):
        super().__init__(classify_path, labels)
        self.detect_path = detect_path
        self.min_detect_conf = min_detect_conf
        self.classify_model = None
        self.detect_model = None
        self._load_model()

    def _load_model(self):
        from ultralytics import YOLO
        self.classify_model = YOLO(self.model_path)
        self.detect_model = YOLO(self.detect_path)

    def predict(self, image: Image.Image) -> PredictionResult:
        classify_results = self.classify_model(image, verbose=False)[0]
        
        probs = classify_results.probs
        class_id = probs.top1
        classify_confidence = float(probs.top1conf)
        class_name = self.classify_model.names[class_id]

        is_disaster = not class_name.lower().startswith("no")

        if not is_disaster:
            return PredictionResult(
                detected=False,
                confidence=round(classify_confidence, 3),
                label=class_name
            )
        if class_name.lower() in ["campfire", "controlledfire"]:
            return PredictionResult(
                detected=True,
                confidence=round(classify_confidence, 3),
                label=class_name
            )

        detect_results = self.detect_model(image, conf=0.25, verbose=False)[0]
        boxes = detect_results.boxes

        if len(boxes) == 0:
            return PredictionResult(
                detected=False,
                confidence=round(classify_confidence, 3),
                label=f"{class_name}_no_objects"
            )

        valid_boxes = [box for box in boxes if float(box.conf[0]) >= self.min_detect_conf]

        if len(valid_boxes) == 0:
            best_weak = boxes[boxes.conf.argmax()]
            conf = float(best_weak.conf[0])
            return PredictionResult(
                detected=False,
                confidence=round(conf, 3),
                label=f"{class_name}_needs_review"
            )

        best = max(valid_boxes, key=lambda b: float(b.conf[0]))
        detect_confidence = float(best.conf[0])
        
        severity = self._calculate_severity(detect_confidence)
        combined_confidence = (classify_confidence + detect_confidence) / 2

        return PredictionResult(
            detected=True,
            confidence=round(combined_confidence, 3),
            label=f"{class_name}_{severity}"
        )

    def _calculate_severity(self, confidence: float) -> str:
        conf_percent = confidence * 100
        
        if conf_percent < 50:
            return "low"
        elif conf_percent < 60:
            return "moderate"
        elif conf_percent < 80:
            return "severe"
        else:
            return "high"


class ClassificationOnlyDetector(BaseDetector):
    def __init__(self, classify_path: str, labels: list[str]):
        super().__init__(classify_path, labels)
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


# COMMENTED OUT - Accident detection has more false positives than classification
# Keeping code for future when a better detection model is available
#
# class HybridAccidentDetector(BaseDetector):
#     def __init__(self, classify_path: str, detect_path: str, labels: list[str], min_detect_conf: float = 0.4):
#         super().__init__(classify_path, labels)
#         self.detect_path = detect_path
#         self.min_detect_conf = min_detect_conf
#         self.classify_model = None
#         self.detect_model = None
#         self._load_model()
#
#     def _load_model(self):
#         from ultralytics import YOLO
#         self.classify_model = YOLO(self.model_path)
#         self.detect_model = YOLO(self.detect_path)
#
#     def predict(self, image: Image.Image) -> PredictionResult:
#         classify_results = self.classify_model(image, verbose=False)[0]
#         
#         probs = classify_results.probs
#         class_id = probs.top1
#         classify_confidence = float(probs.top1conf)
#         class_name = self.classify_model.names[class_id]
#
#         is_disaster = not class_name.lower().startswith("no")
#
#         if not is_disaster:
#             return PredictionResult(
#                 detected=False,
#                 confidence=round(classify_confidence, 3),
#                 label=class_name
#             )
#
#         detect_results = self.detect_model(image, conf=0.25, verbose=False)[0]
#         boxes = detect_results.boxes
#
#         if len(boxes) == 0:
#             return PredictionResult(
#                 detected=False,
#                 confidence=round(classify_confidence, 3),
#                 label=f"{class_name}_no_objects"
#             )
#
#         valid_boxes = [box for box in boxes if float(box.conf[0]) >= self.min_detect_conf]
#
#         if len(valid_boxes) == 0:
#             best_weak = boxes[boxes.conf.argmax()]
#             conf = float(best_weak.conf[0])
#             return PredictionResult(
#                 detected=False,
#                 confidence=round(conf, 3),
#                 label=f"{class_name}_needs_review"
#             )
#
#         best = max(valid_boxes, key=lambda b: float(b.conf[0]))
#         detect_confidence = float(best.conf[0])
#         
#         severity = self._calculate_severity(detect_confidence)
#         combined_confidence = (classify_confidence + detect_confidence) / 2
#
#         return PredictionResult(
#             detected=True,
#             confidence=round(combined_confidence, 3),
#             label=f"accident_{severity}"
#         )
#
#     def _calculate_severity(self, confidence: float) -> str:
#         conf_percent = confidence * 100
#         
#         if conf_percent < 50:
#             return "low"
#         elif conf_percent < 60:
#             return "moderate"
#         elif conf_percent < 80:
#             return "severe"
#         else:
#             return "high"


FLOOD_LABELS = ["flood", "noflood"]
FIRE_LABELS = ["buildingfire",'wildfire', "controlledfire", "vehiclefire", "campfire", "nofire"]
ACCIDENT_LABELS = ["accident", "noaccident"]

MODEL_CONFIG = {
    "FL": (
        settings.flood_classify_path,
        settings.flood_detect_path,
        FLOOD_LABELS,
        0.25
    ),
    "FR": (
        settings.fire_classify_path,
        settings.fire_detect_path,
        FIRE_LABELS,
        0.4
    ),
    "AC": (
        settings.accident_classify_path,
        None,
        ACCIDENT_LABELS,
        None
    ),
}


def get_detector(disaster_type: str) -> BaseDetector:
    if disaster_type not in MODEL_CONFIG:
        raise ValueError(f"Unknown disaster type: {disaster_type}")

    classify_path, detect_path, labels, min_conf = MODEL_CONFIG[disaster_type]

    if disaster_type == "FL":
        # return HybridFloodDetector(classify_path, detect_path, labels, min_conf)
        return ClassificationOnlyDetector(classify_path, labels)
    elif disaster_type == "FR":
        return HybridFireDetector(classify_path, detect_path, labels, min_conf)
    elif disaster_type == "AC":
        return ClassificationOnlyDetector(classify_path, labels)