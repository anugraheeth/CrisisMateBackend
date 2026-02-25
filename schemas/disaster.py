from enum import Enum
from datetime import datetime
from pydantic import BaseModel, Field

# Disaster Type Codes
class DisasterType(str, Enum):
    FLOOD = "FL"
    FIRE = "FR"
    ACCIDENT = "AC"

# Coordinates

class Coordinates(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)


class DetectionRequest(BaseModel):
    coordinates: Coordinates
    disaster_type: DisasterType
    user_id: str | None = None 


# Model Prediction Result 


class PredictionResult(BaseModel):
    detected: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    label: str                          


# API Response 

class DetectionResponse(BaseModel):
    success: bool
    message: str
    prediction: PredictionResult | None = None
