import random
from PIL import Image
from schemas.disaster import PredictionResult
from config.settings import settings

# BASE CLASS
# Every detector (flood or fire or accident) inherits this.
# This is the contract — predict() is the only
# method the rest of the app calls.

class BaseDetector:
    def __init__(self, model_path: str, labels: list[str]):
        self.model_path = model_path
        self.labels = labels          
        self.model = None            

    def predict(self, image: Image.Image) -> PredictionResult:
        raise NotImplementedError("Subclasses must implement predict()")

# FLOOD DETECTOR

class FloodDetector(BaseDetector):
    def __init__(self, model_path: str, labels: list[str], min_confidence: float = 0.25):
        super().__init__(model_path, labels)
        self.min_confidence = min_confidence
        self._load_model()

    def _load_model(self):
        from ultralytics import YOLO
        self.model = YOLO(self.model_path)

    def predict(self, image_path: str) -> PredictionResult:
        """
        Simple, direct flood detection - similar to FastAPI approach.
        Takes image path instead of PIL Image.
        """
        # Run YOLO prediction directly on file path
        results = self.model.predict(
            source=image_path,
            conf=self.min_confidence,
            save=False,
            verbose=False
        )[0]
        
        boxes = results.boxes

        if len(boxes) == 0:
            return PredictionResult(detected=False, confidence=0.0, label="none")

        # Pick the detection with highest confidence
        best_box = boxes[0]
        for box in boxes[1:]:
            if float(box.conf[0]) > float(best_box.conf[0]):
                best_box = box

        confidence = float(best_box.conf[0])
        class_index = int(best_box.cls[0])
        label = self.model.names[class_index] if class_index in self.model.names else "unknown"

        return PredictionResult(
            detected=True,
            confidence=round(confidence, 3),
            label=label
        )
    
# FIRE DETECTOR
# Fire-specific detector with severity classification.
# Uses lower confidence threshold (0.4) but adds severity
# levels to help assess urgency.

class FireDetector(BaseDetector):
    def __init__(self, model_path: str, labels: list[str], min_confidence: float = 0.4):
        super().__init__(model_path, labels)
        self.min_confidence = min_confidence  # 40% minimum to detect
        self._load_model()

    def _load_model(self):
        from ultralytics import YOLO
        self.model = YOLO(self.model_path)

    def predict(self, image: Image.Image) -> PredictionResult:
        results = self.model(image, conf=0.25, verbose=False)[0]
        boxes = results.boxes

        if len(boxes) == 0:
            return PredictionResult(detected=False, confidence=0.0, label="none")

        # Filter for detections above minimum confidence (40%)
        valid_boxes = [box for box in boxes if float(box.conf[0]) >= self.min_confidence]

        if len(valid_boxes) == 0:
            best_weak = boxes[boxes.conf.argmax()]
            conf = float(best_weak.conf[0])
            class_index = int(best_weak.cls[0])
            class_name = self.model.names[class_index] if class_index in self.model.names else "unknown"
            
            return PredictionResult(
                detected=False,
                confidence=round(conf, 3),
                label=f"{class_name}_needs_review"
            )

        # Pick highest confidence detection
        best = valid_boxes[0]
        for box in valid_boxes[1:]:
            if float(box.conf[0]) > float(best.conf[0]):
                best = box

        confidence = float(best.conf[0])
        class_index = int(best.cls[0])
        class_name = self.model.names[class_index] if class_index in self.model.names else "unknown"

        # Calculate severity based on confidence
        severity = self._calculate_severity(confidence)
        
        # Append severity to label for better context
        label = f"{class_name}_{severity}"

        return PredictionResult(
            detected=True,
            confidence=round(confidence, 3),
            label=label
        )

    def _calculate_severity(self, confidence: float,) -> str:
        """
        Maps confidence to severity level as per your logic:
        < 40%: needs_review (but this won't reach here due to filter)
        40-50%: low
        50-60%: moderate
        60-80%: severe
        >= 80%: high
        """
        conf_percent = confidence * 100
        
        if conf_percent < 50:
            return "low"
        elif conf_percent < 60:
            return "moderate"
        elif conf_percent < 80 :
            return "severe"
        else:
            return "high"


# ACCIDENT DETECTOR

class AccidentDetector(BaseDetector):
    def __init__(self, model_path: str, labels: list[str], min_confidence: float = 0.4):
        super().__init__(model_path, labels)
        self.min_confidence = min_confidence  # 40% minimum to detect
        self._load_model()

    def _load_model(self):
        from ultralytics import YOLO
        self.model = YOLO(self.model_path)

    def predict(self, image: Image.Image) -> PredictionResult:
        results = self.model(image, conf=0.25, verbose=False)[0]
        boxes = results.boxes

        if len(boxes) == 0:
            return PredictionResult(detected=False, confidence=0.0, label="none")

        # Filter for detections above minimum confidence (40%)
        valid_boxes = [box for box in boxes if float(box.conf[0]) >= self.min_confidence]

        if len(valid_boxes) == 0:
            # Found something but below 40% - needs review
            best_weak = boxes[boxes.conf.argmax()]
            conf = float(best_weak.conf[0])
            class_index = int(best_weak.cls[0])
            class_name = self.model.names[class_index] if class_index in self.model.names else "unknown"
            
            return PredictionResult(
                detected=False,
                confidence=round(conf, 3),
                label=f"{class_name}_needs_review"
            )

        # Pick highest confidence detection
        best = valid_boxes[0]
        for box in valid_boxes[1:]:
            if float(box.conf[0]) > float(best.conf[0]):
                best = box

        confidence = float(best.conf[0])
        class_index = int(best.cls[0])
        class_name = self.model.names[class_index] if class_index in self.model.names else "unknown"

        # Calculate severity based on confidence
        severity = self._calculate_severity(confidence)
        
        # Append severity to label for better context
        label = f"{class_name}_{severity}"

        return PredictionResult(
            detected=True,
            confidence=round(confidence, 3),
            label=label
        )

    def _calculate_severity(self, confidence: float) -> str:
        """
        Maps confidence to severity level as per your logic:
        < 40%: needs_review (but this won't reach here due to filter)
        40-50%: low
        50-60%: moderate
        60-80%: severe
        >= 80%: high
        """
        conf_percent = confidence * 100
        
        if conf_percent < 50:
            return "low"
        elif conf_percent < 60:
            return "moderate"
        elif conf_percent < 80:
            return "severe"
        else:
            return "high"



# Labels each model can output

FLOOD_LABELS = ["flood", "flash_flood", "waterlogging"]
FIRE_LABELS = ['wildfire', 'severe_fire', 'candle', 'campfire','lighter', 'smoke', 'not_fire']
ACCIDENT_LABELS = ["accident"]

# Maps disaster type code (model_path, labels, context_model_path, min_confidence)
MODEL_CONFIG = {
    "FL": (
        settings.flood_model_path,
        FLOOD_LABELS,
        None,
        settings.flood_min_confidence,       
    ),
    "FR": (
        settings.fire_model_path,
        FIRE_LABELS,
        None,  # No context model for fire
        0.4,   # 40% minimum confidence for fire
    ),
    "AC": (
        settings.accident_model_path,
        ACCIDENT_LABELS,
        None,  # No context model for accident
        0.4,   # Standard threshold
    ),
}


def get_detector(disaster_type: str) -> BaseDetector:
    """
    Factory function.
    Pass in "FL", "FR", or "AC" — returns the correct detector instance.
    Automatically picks Mock or Real based on settings.mock_models.
    """
    if disaster_type not in MODEL_CONFIG:
        raise ValueError(f"Unknown disaster type: {disaster_type}")

    model_path, labels, context_path, min_conf = MODEL_CONFIG[disaster_type]

    if disaster_type == "FR":
        return FireDetector(
            model_path=model_path,
            labels=labels,
            min_confidence=min_conf
        )
    if disaster_type == "FL":
        return FloodDetector(
            model_path=model_path,
            labels=labels,
            min_confidence=min_conf  
        )
    if disaster_type == "AC":
        return AccidentDetector(
            model_path=model_path,
            labels=labels,
            min_confidence=min_conf
        )