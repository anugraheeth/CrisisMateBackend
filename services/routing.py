from PIL import Image
from schemas.disaster import DisasterType, DetectionRequest, PredictionResult
from models.hybrid import get_detector
from config.settings import settings


def route_and_detect(image: Image.Image, request: DetectionRequest) -> PredictionResult:
    """
    Core routing function.
    Reads disaster_type from the request (FL / FR / AC)
    Gets the correct detector via factory
    Runs prediction on the image
    Returns the PredictionResult
    """
    disaster_type_code = request.disaster_type.value  # "FL", "FR", or "AC"

    detector = get_detector(disaster_type_code)

    prediction = detector.predict(image)


    return prediction
