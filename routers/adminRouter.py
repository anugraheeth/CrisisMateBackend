from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse
import asyncio
import json
from pydantic import BaseModel
from config.firebase_config import db
from utils.auth import require_admin

router = APIRouter(
    prefix="/admin",
    tags=["Admin"]
)

class UpdateStatusRequest(BaseModel):
    status: str

@router.get("/incidents")
async def get_all_incidents(admin_user: dict = Depends(require_admin)):
    try:
        # Fetch from private
        incidents_ref = db.collection("incidents_private")
        docs = incidents_ref.stream()

        incidents = []
        # Add private incidents
        for doc in docs:
            data = doc.to_dict()
            data["id"] = doc.id
            incidents.append(data)

        return {
            "success": True,
            "count": len(incidents),
            "data": incidents
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/verifications")
async def get_all_verifications(admin_user: dict = Depends(require_admin)):
    try:
        # Fetch from verification collection
        review_ref = db.collection("verification")
        review_docs = review_ref.stream()

        incidents = []
        for doc in review_docs:
            data = doc.to_dict()
            data["id"] = doc.id
            incidents.append(data)

        return {
            "success": True,
            "count": len(incidents),
            "data": incidents
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/incidents/{incident_id}")
async def get_incident_by_id(incident_id: str, admin_user: dict = Depends(require_admin)):
    try:
        doc = db.collection("incidents").document(incident_id).get()

        if not doc.exists:
            raise HTTPException(status_code=404, detail="Incident not found")

        data = doc.to_dict()
        data["id"] = doc.id

        return {
            "success": True,
            "data": data
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/incidents/status/{status}")
async def get_incidents_by_status(status: str, admin_user: dict = Depends(require_admin)):
    try:
        query = db.collection("incidents").where("status", "==", status)
        docs = query.stream()

        incidents = []
        for doc in docs:
            data = doc.to_dict()
            data["id"] = doc.id
            incidents.append(data)

        return {
            "success": True,
            "count": len(incidents),
            "data": incidents
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/incidents/latest/{limit}")
async def get_latest_incidents(limit: int = 10, admin_user: dict = Depends(require_admin)):
    try:
        query = (
            db.collection("incidents")
            .order_by("timestamp", direction="DESCENDING")
            .limit(limit)
        )

        docs = query.stream()

        incidents = []
        for doc in docs:
            data = doc.to_dict()
            data["id"] = doc.id
            incidents.append(data)

        return {
            "success": True,
            "count": len(incidents),
            "data": incidents
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.patch("/incidents/{incident_id}/status")
async def update_incident_status(incident_id: str, payload: UpdateStatusRequest, admin_user: dict = Depends(require_admin)):
    try:
        # Check review collection first
        review_ref = db.collection("verification").document(incident_id)
        private_ref = db.collection("incidents_private").document(incident_id)
        live_ref = db.collection("incidents_live").document(incident_id)

        review_doc = review_ref.get()
        private_doc = private_ref.get()

        if not review_doc.exists and not private_doc.exists:
            raise HTTPException(status_code=404, detail="Incident not found")

        #  Confirming from Review
        if review_doc.exists and payload.status.upper() == "ACTIVE":
            data = review_doc.to_dict()
            data["status"] = "ACTIVE"
            data.pop("review_required", None)

            #  Update private status
            private_ref.set(data) 

            #  Add to live
            from datetime import timedelta
            created_at = data.get("created_at")
            if not created_at:
                from datetime import datetime
                created_at = datetime.utcnow()
                
            expires_at = created_at + timedelta(days=3)
            
            live_data = {
                "latitude": data["latitude"],
                "longitude": data["longitude"],
                "incident_type": data["incident_type"],
                "status": "ACTIVE",
                "created_at": created_at,
                "expires_at": expires_at,
                "confidence_score": data.get("confidence_score", 0),
            }
            live_ref.set(live_data)

            #  Delete from review
            review_ref.delete()

            return {
                "success": True,
                "message": "Incident confirmed and moved to live",
                "id": incident_id,
                "new_status": "ACTIVE"
            }

        # Standard status update
        if private_doc.exists:
            private_ref.update({"status": payload.status})
            
        if live_ref.get().exists:
            live_ref.update({"status": payload.status})

        return {
            "success": True,
            "message": "Incident status updated successfully",
            "id": incident_id,
            "new_status": payload.status
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/incidents/{incident_id}")
async def delete_incident(incident_id: str, admin_user: dict = Depends(require_admin)):
    try:
        db.collection("verification").document(incident_id).delete()
        db.collection("incidents_private").document(incident_id).delete()
        db.collection("incidents_live").document(incident_id).delete()
        db.collection("incidents_review").document(incident_id).delete()

        return {
            "success": True,
            "message": "Incident deleted successfully",
            "id": incident_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/incidents/stream/live")
async def stream_incidents(admin_user: dict = Depends(require_admin)):
    async def event_generator():
        while True:
            try:
                incidents_ref = db.collection("incidents_private")
                docs = incidents_ref.stream()
                incidents = []
                for doc in docs:
                    data = doc.to_dict()
                    data["id"] = doc.id
                    incidents.append(data)
                yield f"data: {json.dumps({'data': incidents, 'count': len(incidents)})}\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
            await asyncio.sleep(30)  # Check Firestore every 5 seconds
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )