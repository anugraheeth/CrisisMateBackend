from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from schemas.disaster import DetectionResponse
from services.routing import route_and_detect
from utils.helpers import validate_and_open_image, parse_request_params

from pathlib import Path
from datetime import datetime
import shutil

from config.firebase_config import db
from datetime import timedelta
import uuid

import cloudinary.uploader


# log images incoming
BASE_IMAGE_LOG_DIR = Path("image_log")
BASE_IMAGE_LOG_DIR.mkdir(parents=True, exist_ok=True)


router = APIRouter(prefix="/api/v1", tags=["Disaster Detection"])

# POST /api/v1/detect

@router.post("/detect", response_model=DetectionResponse)
async def detect_disaster(
    image: UploadFile = File(...),
    params: str = Form(...)
):
    # Validate image and parse params 
    try:
        pil_image, content = await validate_and_open_image(image)
        request = parse_request_params(params)
        print(f"Received detection request: {request}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Save image locally using already-read bytes
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
    file_extension = Path(image.filename).suffix or ".jpg"
    saved_image_path = BASE_IMAGE_LOG_DIR / f"{timestamp}{file_extension}"

    with saved_image_path.open("wb") as buffer:
        buffer.write(content)

    # Run detection
    prediction = route_and_detect(pil_image, request)

    if not prediction.detected:
        return DetectionResponse(
            success=True,
            message="No disaster detected in the image.",
            prediction=prediction,
        )

    incident_id = str(uuid.uuid4())
    created_at = datetime.utcnow()
    expires_at = created_at + timedelta(days=3)

    latitude = request.coordinates.latitude
    longitude = request.coordinates.longitude
    incident_type = prediction.label
    confidence_score = prediction.confidence
    user_id = request.user_id

    # Upload image to Cloudinary (private)
    try:
        upload_result = cloudinary.uploader.upload(
            str(saved_image_path),
            folder="incidents_private",
            public_id=incident_id,
            resource_type="image"
        )
        image_public_id = upload_result["public_id"]
    except Exception as e:
        print(f"Cloudinary upload failed: {str(e)}")
        # Fallback to local path if upload fails for some reason
        image_public_id = f"local_{timestamp}"

    incident_data = {
        "latitude": latitude,
        "longitude": longitude,
        "incident_type": incident_type,
        "user_id": user_id,
        "confidence_score": confidence_score,
        "image_public_id": image_public_id,
        "created_at": created_at,
    }

    if confidence_score < 0.90:
        # LOW CONFIDENCE -> Needs Manual Review
        print(f"Low confidence ({confidence_score:.2f}). Routing to verification.")
        incident_data["status"] = "not confirmed"
        incident_data["review_required"] = True
        
        db.collection("verification").document(incident_id).set(incident_data)
        
        message = "Incident report received. Pending manual verification due to low confidence."
    else:
        # HIGH CONFIDENCE -> Live Incident
        print(f"High confidence ({confidence_score:.2f}). Routing to live.")
        incident_data["status"] = "ACTIVE"
        
        # Store private document
        db.collection("incidents_private").document(incident_id).set(incident_data)

        # Store live document 
        live_data = {
            "latitude": latitude,
            "longitude": longitude,
            "incident_type": incident_type,
            "status": "ACTIVE",
            "created_at": created_at,
            "expires_at": expires_at,
            "confidence_score": confidence_score,
        }
        db.collection("incidents_live").document(incident_id).set(live_data)

        # Store notification
        db.collection("notifications").document(incident_id).set({
            "latitude": latitude,
            "longitude": longitude,
            "incident_type": incident_type,
            "created_at": created_at,
            "confidence_score": confidence_score,
            "user_id": user_id,
        })
        
        message = "Disaster detected successfully. Incident is LIVE."

    return DetectionResponse(
        success=True,
        message=message,
        prediction=prediction,
    )