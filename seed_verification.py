import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import uuid
from datetime import datetime
from config.firebase_config import db

def add_sample_verification():
    incident_id = str(uuid.uuid4())
    data = {
        "latitude": 34.0522,
        "longitude": -118.2437,
        "incident_type": "fire",
        "user_id": "sample_user_001",
        "confidence_score": 0.75,
        "image_public_id": "sample_image_xyz",
        "created_at": datetime.utcnow(),
        "status": "not confirmed",
        "review_required": True
    }
    
    db.collection("verification").document(incident_id).set(data)
    print(f"✅ Successfully added sample verification document!")
    print(f"Document ID: {incident_id}")
    print(f"Collection: verification")
    print(f"Data: {data}")

if __name__ == "__main__":
    add_sample_verification()
