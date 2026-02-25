from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
import asyncio
import json
from pydantic import BaseModel
from config.firebase_config import db

router = APIRouter(
    prefix="/admin",
    tags=["Admin"]
)

class UpdateStatusRequest(BaseModel):
    status: str

@router.get("/incidents")
async def get_all_incidents():
    try:
        incidents_ref = db.collection("incidents_private")
        docs = incidents_ref.stream()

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


@router.get("/incidents/{incident_id}")
async def get_incident_by_id(incident_id: str):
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
async def get_incidents_by_status(status: str):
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
async def get_latest_incidents(limit: int = 10):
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
async def update_incident_status(incident_id: str, payload: UpdateStatusRequest):
    try:
        private_ref = db.collection("incidents_private").document(incident_id)
        live_ref = db.collection("incidents_live").document(incident_id)

        private_doc = private_ref.get()
        if not private_doc.exists:
            raise HTTPException(status_code=404, detail="Incident not found")

        # Update private collection
        private_ref.update({
            "status": payload.status
        })

        # Update live collection if it exists
        live_doc = live_ref.get()
        if live_doc.exists:
            live_ref.update({
                "status": payload.status
            })

        return {
            "success": True,
            "message": "Incident status updated successfully",
            "id": incident_id,
            "new_status": payload.status
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/incidents/stream/live")
async def stream_incidents():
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