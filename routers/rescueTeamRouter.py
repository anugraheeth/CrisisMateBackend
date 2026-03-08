from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Optional
from config.firebase_config import db
from google.cloud.firestore_v1 import FieldFilter
from datetime import datetime, timezone
import math
from utils.auth import get_current_user, require_admin

router = APIRouter(
    prefix="/teams",
    tags=["Rescue Teams"]
)

# Request / Response Models

class TeamMember(BaseModel):
    name: str
    phone: str = ""
    role: str = "member"  # "leader" | "member"

class RegisterTeamRequest(BaseModel):
    name: str
    type: str  # "government" | "volunteer"
    specialization: str
    owner_id: str
    owner_email: str
    latitude: float
    longitude: float
    phone: str
    members: List[TeamMember] = []

class UpdateTeamStatusRequest(BaseModel):
    status: str  # "active" | "responding" | "on_scene" | "inactive"

class RespondToIncidentRequest(BaseModel):
    incident_id: str

class AddMemberRequest(BaseModel):
    name: str
    phone: str = ""

class UpdateLocationRequest(BaseModel):
    latitude: float
    longitude: float


# Endpoints     

@router.post("/register")
async def register_team(payload: RegisterTeamRequest, user: dict = Depends(get_current_user)):
    """Register a new rescue team"""
    try:
        # Enforce that the authenticated user is registering for themselves
        if user.get("uid") != payload.owner_id:
            raise HTTPException(status_code=403, detail="Can only register a team for your own account")

        team_data = {
            "name": payload.name,
            "type": payload.type,
            "specialization": payload.specialization,
            "status": "active",
            "ownerId": payload.owner_id,
            "ownerEmail": payload.owner_email,
            "latitude": payload.latitude,
            "longitude": payload.longitude,
            "phone": payload.phone,
            "members": [m.dict() for m in payload.members],
            "assignedIncidentId": None,
            "createdAt": datetime.now(timezone.utc).isoformat(),
        }

        # Auto-generate doc ID
        doc_ref = db.collection("teams").document()
        team_data["id"] = doc_ref.id
        doc_ref.set(team_data)

        return {
            "success": True,
            "message": "Team registered successfully",
            "data": team_data
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/")
async def get_all_teams(admin_user: dict = Depends(require_admin)):
    """Get all rescue teams (Admin only)"""
    try:
        docs = db.collection("teams").stream()

        teams = []
        for doc in docs:
            data = doc.to_dict()
            data["id"] = doc.id
            teams.append(data)

        return {
            "success": True,
            "count": len(teams),
            "data": teams
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{team_id}")
async def get_team_by_id(team_id: str, user: dict = Depends(get_current_user)):
    """Get a specific team by ID"""
    try:
        doc = db.collection("teams").document(team_id).get()

        if not doc.exists:
            raise HTTPException(status_code=404, detail="Team not found")

        data = doc.to_dict()
        data["id"] = doc.id

        return {
            "success": True,
            "data": data
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/owner/{owner_id}")
async def get_team_by_owner(owner_id: str, user: dict = Depends(get_current_user)):
    """Get the team belonging to a specific owner (team leader)"""
    try:
        if user.get("uid") != owner_id and user.get("role") != "admin":
             raise HTTPException(status_code=403, detail="Cannot access another owner's team")

        query = db.collection("teams").where(
            filter=FieldFilter("ownerId", "==", owner_id)
        )
        docs = query.stream()

        teams = []
        for doc in docs:
            data = doc.to_dict()
            data["id"] = doc.id
            teams.append(data)

        if not teams:
            raise HTTPException(status_code=404, detail="No team found for this owner")

        return {
            "success": True,
            "data": teams[0]  # One account per team leader
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status/{status}")
async def get_teams_by_status(status: str, admin_user: dict = Depends(require_admin)):
    """Get teams filtered by status (Admin only)"""
    try:
        query = db.collection("teams").where(
            filter=FieldFilter("status", "==", status)
        )
        docs = query.stream()

        teams = []
        for doc in docs:
            data = doc.to_dict()
            data["id"] = doc.id
            teams.append(data)

        return {
            "success": True,
            "count": len(teams),
            "data": teams
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/{team_id}/status")
async def update_team_status(team_id: str, payload: UpdateTeamStatusRequest, user: dict = Depends(get_current_user)):
    """Update a team's status (active / responding / on_scene / inactive)"""
    try:
        doc_ref = db.collection("teams").document(team_id)
        doc = doc_ref.get()

        if not doc.exists:
            raise HTTPException(status_code=404, detail="Team not found")

        if doc.to_dict().get("ownerId") != user.get("uid"):
            raise HTTPException(status_code=403, detail="Not authorized to modify this team")

        update_data = {"status": payload.status}

        # Clear assigned incident when going back to active
        if payload.status == "active":
            update_data["assignedIncidentId"] = None

        doc_ref.update(update_data)

        return {
            "success": True,
            "message": "Team status updated",
            "id": team_id,
            "new_status": payload.status
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/{team_id}/respond")
async def respond_to_incident(team_id: str, payload: RespondToIncidentRequest, user: dict = Depends(get_current_user)):
    """Mark a team as responding to a specific incident"""
    try:
        doc_ref = db.collection("teams").document(team_id)
        doc = doc_ref.get()

        if not doc.exists:
            raise HTTPException(status_code=404, detail="Team not found")

        if doc.to_dict().get("ownerId") != user.get("uid"):
            raise HTTPException(status_code=403, detail="Not authorized to modify this team")

        doc_ref.update({
            "status": "responding",
            "assignedIncidentId": payload.incident_id
        })

        return {
            "success": True,
            "message": f"Team is now responding to incident {payload.incident_id}",
            "id": team_id,
            "incident_id": payload.incident_id
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{team_id}/members")
async def add_team_member(team_id: str, payload: AddMemberRequest, user: dict = Depends(get_current_user)):
    """Add a member to a team"""
    try:
        from google.cloud.firestore_v1 import ArrayUnion

        doc_ref = db.collection("teams").document(team_id)
        doc = doc_ref.get()

        if not doc.exists:
            raise HTTPException(status_code=404, detail="Team not found")

        if doc.to_dict().get("ownerId") != user.get("uid"):
            raise HTTPException(status_code=403, detail="Not authorized to modify this team")

        new_member = {"name": payload.name, "phone": payload.phone, "role": "member"}
        doc_ref.update({"members": ArrayUnion([new_member])})

        return {
            "success": True,
            "message": f"Member '{payload.name}' added to team",
            "member": new_member
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{team_id}/members/{member_name}")
async def remove_team_member(team_id: str, member_name: str, user: dict = Depends(get_current_user)):
    """Remove a member from a team by name"""
    try:
        doc_ref = db.collection("teams").document(team_id)
        doc = doc_ref.get()

        if not doc.exists:
            raise HTTPException(status_code=404, detail="Team not found")

        data = doc.to_dict()
        if data.get("ownerId") != user.get("uid"):
            raise HTTPException(status_code=403, detail="Not authorized to modify this team")
        updated_members = [m for m in data.get("members", []) if m.get("name") != member_name]

        if len(updated_members) == len(data.get("members", [])):
            raise HTTPException(status_code=404, detail=f"Member '{member_name}' not found")

        doc_ref.update({"members": updated_members})

        return {
            "success": True,
            "message": f"Member '{member_name}' removed from team"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/{team_id}/location")
async def update_team_location(team_id: str, payload: UpdateLocationRequest, user: dict = Depends(get_current_user)):
    """Update a team's current location"""
    try:
        doc_ref = db.collection("teams").document(team_id)
        doc = doc_ref.get()

        if not doc.exists:
            raise HTTPException(status_code=404, detail="Team not found")

        if doc.to_dict().get("ownerId") != user.get("uid"):
            raise HTTPException(status_code=403, detail="Not authorized to modify this team")

        doc_ref.update({
            "latitude": payload.latitude,
            "longitude": payload.longitude
        })

        return {
            "success": True,
            "message": "Team location updated",
            "id": team_id,
            "latitude": payload.latitude,
            "longitude": payload.longitude
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{team_id}/nearby-incidents")
async def get_nearby_incidents(team_id: str, radius_km: float = 50.0, user: dict = Depends(get_current_user)):
    """Get incidents near a team's location, sorted by distance"""
    try:
        # Get team location
        team_doc = db.collection("teams").document(team_id).get()
        if not team_doc.exists:
            raise HTTPException(status_code=404, detail="Team not found")

        team = team_doc.to_dict()
        team_lat = team["latitude"]
        team_lng = team["longitude"]

        # Get all incidents
        docs = db.collection("incidents_private").stream()

        nearby = []
        for doc in docs:
            incident = doc.to_dict()
            incident["id"] = doc.id

            inc_lat = incident.get("latitude", 0)
            inc_lng = incident.get("longitude", 0)

            dist = _haversine(team_lat, team_lng, inc_lat, inc_lng)

            if dist <= radius_km:
                incident["distance"] = round(dist, 2)
                nearby.append(incident)

        # Sort by distance
        nearby.sort(key=lambda x: x["distance"])

        return {
            "success": True,
            "count": len(nearby),
            "radius_km": radius_km,
            "data": nearby
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


#  Helpers 

def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance between two lat/lng points in km"""
    R = 6371  # Earth's radius in km
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lon / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
