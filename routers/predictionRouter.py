import asyncio
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

# Model loaded once at import time


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "prediction_model" / "flood_prediction_model_imd_enhanced.pkl"

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model file not found: {MODEL_PATH}")

_model = joblib.load(MODEL_PATH)

_FEATURE_IMPORTANCE = dict(zip(
    _model.feature_names_in_,
    _model.feature_importances_ * 100,
))



# Router

router = APIRouter(prefix="/prediction", tags=["Prediction"])



# Static lookup tables keyed by (int(lat), int(lon))

_FLOOD_SEASON_MONTHS = {6, 7, 8, 9, 10}

_HISTORICAL_FLOOD_GRID: dict[tuple[int, int], int] = {
    # Kerala
    (8,  76): 7,  (8,  77): 6,
    (9,  76): 8,  (9,  77): 8,
    (10, 75): 9,  (10, 76): 9,  (10, 77): 9,
    (11, 75): 7,  (11, 76): 8,  (11, 77): 8,
    (12, 74): 5,  (12, 75): 6,
    # Tamil Nadu
    (13, 80): 6,  (11, 79): 5,  (10, 78): 4,  (9, 78): 4,
    # Karnataka
    (15, 74): 5,  (14, 75): 5,  (12, 76): 4,
    # Andhra Pradesh
    (16, 80): 6,  (16, 81): 6,  (17, 81): 5,  (14, 79): 5,
    # Odisha
    (20, 85): 7,  (19, 84): 6,  (21, 86): 6,
    # West Bengal
    (22, 88): 7,  (22, 89): 6,  (23, 88): 5,
    # Assam
    (26, 91): 6,  (26, 92): 7,  (27, 94): 5,
    # Bihar
    (25, 85): 7,  (26, 87): 8,  (25, 86): 7,
    # UP / Delhi
    (26, 83): 5,  (26, 81): 4,  (28, 77): 5,
    # Gujarat
    (23, 72): 5,  (24, 72): 6,  (21, 72): 4,
    # Maharashtra
    (19, 72): 8,  (17, 74): 5,  (17, 73): 5,  (18, 73): 4,
    # Uttarakhand / HP / J&K / Sikkim / Leh
    (30, 79): 5,  (30, 78): 4,  (29, 80): 5,
    (32, 76): 4,  (31, 77): 3,
    (33, 74): 5,  (34, 74): 4,
    (27, 88): 4,  (34, 77): 4,
}

_POPULATION_DENSITY_GRID: dict[tuple[int, int], float] = {
    # Kerala (Census 2011)
    (8,  76): 1509.0,  (9,  76): 1200.0,  (9,  77): 453.0,
    (10, 75): 1026.0,  (10, 76): 1069.0,  (10, 77): 254.0,
    (11, 75): 1158.0,  (11, 76): 627.0,   (11, 77): 383.0,
    (12, 74): 654.0,   (12, 75): 852.0,
    # Other states
    (13, 80): 7000.0,  (11, 79): 400.0,   (10, 78): 350.0,
    (12, 77): 4000.0,  (15, 74): 120.0,   (14, 75): 200.0,
    (16, 80): 500.0,   (17, 83): 800.0,
    (20, 85): 600.0,
    (22, 88): 8000.0,  (22, 89): 1100.0,
    (26, 91): 600.0,   (26, 92): 400.0,
    (25, 85): 1200.0,  (26, 87): 900.0,
    (28, 77): 11000.0,
    (23, 72): 900.0,   (24, 72): 300.0,   (21, 72): 700.0,
    (19, 72): 20000.0, (17, 74): 200.0,   (17, 73): 350.0,  (18, 73): 600.0,
    (30, 79): 50.0,    (30, 78): 300.0,
    (32, 76): 80.0,    (33, 74): 250.0,
    (27, 88): 80.0,    (34, 77): 10.0,
}

_SOIL_DRAINAGE_GRID: dict[tuple[int, int], int] = {
    # Kerala
    (8,  76): 2,  (9,  76): 1,  (9,  77): 3,
    (10, 75): 2,  (10, 76): 2,  (10, 77): 4,
    (11, 75): 2,  (11, 76): 3,  (11, 77): 4,
    (12, 74): 2,  (12, 75): 2,
    # Other states
    (13, 80): 2,  (10, 78): 2,
    (15, 74): 3,  (14, 75): 3,
    (16, 80): 2,
    (20, 85): 1,
    (22, 88): 1,  (22, 89): 1,
    (26, 91): 2,  (26, 92): 1,
    (25, 85): 1,  (26, 87): 1,
    (28, 77): 2,
    (23, 72): 3,  (24, 72): 2,  (21, 72): 2,
    (19, 72): 1,  (17, 74): 3,  (17, 73): 2,  (18, 73): 3,
    (30, 79): 4,  (30, 78): 3,
    (32, 76): 4,  (33, 74): 3,
    (27, 88): 4,  (34, 77): 5,
}

# BIS IS 1893:2016 seismic zone factors (Zone II=0.1 → Zone V=1.0)
_SEISMIC_ZONE_GRID: dict[tuple[int, int], float] = {
    (34, 77): 1.0,  (33, 74): 1.0,  (34, 74): 1.0,
    (27, 88): 1.0,  (26, 91): 1.0,  (26, 92): 1.0,  (27, 94): 1.0,
    (28, 77): 0.6,  (30, 79): 0.6,  (30, 78): 0.6,
    (32, 76): 0.6,  (31, 77): 0.6,
    (25, 85): 0.6,  (26, 87): 0.6,
    (22, 88): 0.5,
    (19, 72): 0.3,  (18, 73): 0.3,  (17, 73): 0.3,
    (16, 80): 0.3,  (17, 81): 0.3,
    (20, 85): 0.3,  (13, 80): 0.3,
    (8,  76): 0.1,  (9,  76): 0.1,  (9,  77): 0.1,
    (10, 75): 0.1,  (10, 76): 0.1,  (10, 77): 0.2,
    (11, 75): 0.1,  (11, 76): 0.2,  (11, 77): 0.2,
    (12, 74): 0.1,  (12, 75): 0.1,
    (14, 75): 0.2,  (15, 74): 0.2,
}

# GSI National Landslide Susceptibility base scores (0.0–1.0)
_LANDSLIDE_BASE_GRID: dict[tuple[int, int], float] = {
    # Kerala
    (8,  76): 0.35,  (9,  76): 0.30,  (9,  77): 0.55,
    (10, 75): 0.35,  (10, 76): 0.40,  (10, 77): 0.70,
    (11, 75): 0.35,  (11, 76): 0.50,  (11, 77): 0.75,
    (12, 74): 0.30,  (12, 75): 0.40,
    # Western Ghats
    (15, 74): 0.65,  (14, 75): 0.70,
    # Uttarakhand / HP / NE
    (30, 79): 0.75,  (30, 78): 0.60,  (29, 80): 0.70,
    (32, 76): 0.65,  (31, 77): 0.55,
    (27, 88): 0.70,  (27, 94): 0.55,
    (26, 91): 0.35,  (26, 92): 0.40,
    # Low susceptibility plains
    (28, 77): 0.05,  (25, 85): 0.05,  (26, 87): 0.05,
    (13, 80): 0.10,  (19, 72): 0.10,  (22, 88): 0.05,
}


def _grid_lookup(grid: dict, lat: float, lon: float, default):
    return grid.get((int(lat), int(lon)), default)


def _is_flood_season(month: int) -> int:
    return 1 if month in _FLOOD_SEASON_MONTHS else 0



# External API helpers 


_OPEN_METEO_FORECAST  = "https://api.open-meteo.com/v1/forecast"
_OPEN_METEO_ELEVATION = "https://api.open-meteo.com/v1/elevation"
_OVERPASS_API         = "https://overpass-api.de/api/interpreter"
_USGS_API             = "https://earthquake.usgs.gov/fdsnws/event/1/query"
_HTTP_TIMEOUT         = 10.0


async def _fetch_weather(client: httpx.AsyncClient, lat: float, lon: float) -> dict:
    params = {
        "latitude":      lat,
        "longitude":     lon,
        "daily":         "precipitation_sum,relative_humidity_2m_max,temperature_2m_max",
        "hourly":        "precipitation",
        "timezone":      "Asia/Kolkata",
        "past_days":     30,
        "forecast_days": 2,
    }
    r      = await client.get(_OPEN_METEO_FORECAST, params=params, timeout=_HTTP_TIMEOUT)
    r.raise_for_status()
    data   = r.json()
    daily  = data["daily"]
    hourly = data["hourly"]

    precip       = [v if v is not None else 0.0 for v in daily["precipitation_sum"]]
    rainfall_24h = precip[-1]
    rainfall_7d  = sum(precip[-7:])
    rainfall_30d = sum(precip[-30:]) if len(precip) >= 30 else sum(precip)

    humidity_list = [v for v in daily["relative_humidity_2m_max"] if v is not None]
    humidity      = humidity_list[-1] if humidity_list else 70.0

    temp_list   = [v for v in daily["temperature_2m_max"] if v is not None]
    temperature = temp_list[-1] if temp_list else 28.0

    water_level   = min(100.0, round((rainfall_30d / 500.0) * 100, 1))
    hourly_precip = [v if v is not None else 0.0 for v in hourly["precipitation"]]

    return {
        "rainfall_24h_mm":        round(rainfall_24h, 2),
        "rainfall_7d_mm":         round(rainfall_7d,  2),
        "rainfall_30d_mm":        round(rainfall_30d, 2),
        "humidity_pct":           round(humidity, 1),
        "temperature_c":          round(temperature, 1),
        "water_level_percentile": water_level,
        "hourly_precip_forecast": hourly_precip[-24:],
    }


async def _fetch_elevation(client: httpx.AsyncClient, lat: float, lon: float) -> float:
    r    = await client.get(_OPEN_METEO_ELEVATION, params={"latitude": lat, "longitude": lon}, timeout=_HTTP_TIMEOUT)
    r.raise_for_status()
    elev = r.json().get("elevation", [100.0])
    return round(float(elev[0]), 1)


async def _fetch_slope(client: httpx.AsyncClient, lat: float, lon: float, centre_elev: float) -> float:
    delta   = 0.009
    points  = [(lat + delta, lon), (lat - delta, lon), (lat, lon + delta), (lat, lon - delta)]
    lat_str = ",".join(str(p[0]) for p in points)
    lon_str = ",".join(str(p[1]) for p in points)
    try:
        r          = await client.get(_OPEN_METEO_ELEVATION, params={"latitude": lat_str, "longitude": lon_str}, timeout=_HTTP_TIMEOUT)
        r.raise_for_status()
        elevations = r.json().get("elevation", [])
        if not elevations:
            return 1.0
        max_rise = max(abs(e - centre_elev) for e in elevations)
        return round(math.degrees(math.atan(max_rise / 1000.0)), 2)
    except Exception:
        return 1.0


async def _fetch_river_distance(client: httpx.AsyncClient, lat: float, lon: float) -> float:
    bbox  = f"{lat - 0.5},{lon - 0.5},{lat + 0.5},{lon + 0.5}"
    query = f'[out:json][timeout:12];(way["waterway"~"river|stream|canal"]({bbox}););out center 10;'
    try:
        r        = await client.post(_OVERPASS_API, data={"data": query}, timeout=15.0)
        r.raise_for_status()
        elements = r.json().get("elements", [])
        if not elements:
            return 10.0
        min_dist = float("inf")
        for el in elements:
            center = el.get("center", {})
            rlat, rlon = center.get("lat"), center.get("lon")
            if rlat is None or rlon is None:
                continue
            d = _haversine(lat, lon, rlat, rlon)
            if d < min_dist:
                min_dist = d
        return round(min(min_dist, 50.0), 2) if min_dist < float("inf") else 10.0
    except Exception:
        return 10.0


async def _fetch_seismic(client: httpx.AsyncClient, lat: float, lon: float) -> dict:
    start  = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")
    params = {
        "format": "geojson", "latitude": lat, "longitude": lon,
        "maxradiuskm": 300, "minmagnitude": 2.5,
        "starttime": start, "orderby": "magnitude", "limit": 10,
    }
    try:
        r        = await client.get(_USGS_API, params=params, timeout=_HTTP_TIMEOUT)
        r.raise_for_status()
        features = r.json().get("features", [])
        if not features:
            return {"events": 0, "nearest_magnitude": 0.0, "nearest_distance_km": 999.0}
        nearest_dist, nearest_mag = float("inf"), 0.0
        for feat in features:
            coords         = feat["geometry"]["coordinates"]
            eq_lon, eq_lat = coords[0], coords[1]
            dist           = _haversine(lat, lon, eq_lat, eq_lon)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_mag  = feat["properties"]["mag"] or 0.0
        return {
            "events":              len(features),
            "nearest_magnitude":   round(nearest_mag, 1),
            "nearest_distance_km": round(nearest_dist, 1),
        }
    except Exception:
        return {"events": 0, "nearest_magnitude": 0.0, "nearest_distance_km": 999.0}


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R  = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a  = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))



# Secondary risk models


def _compute_landslide_risk(base_score: float, rainfall_24h: float, rainfall_7d: float,
                             slope: float, soil_drainage: int, elevation: float) -> float:
    score = base_score * 100.0

    if rainfall_24h > 200:    score += 25.0
    elif rainfall_24h > 100:  score += 15.0
    elif rainfall_24h > 50:   score += 7.0

    if rainfall_7d > 300:     score += 15.0
    elif rainfall_7d > 150:   score += 8.0

    if slope > 25:            score += 20.0
    elif slope > 15:          score += 12.0
    elif slope > 8:           score += 5.0

    if soil_drainage <= 2 and slope > 8:
        score += 8.0

    if elevation < 50:
        score *= 0.2

    return round(min(score, 99.0), 1)


def _compute_seismic_risk(zone_factor: float, nearest_magnitude: float,
                           nearest_distance_km: float, recent_events: int) -> float:
    base = zone_factor * 40.0

    if nearest_magnitude > 0 and nearest_distance_km < 300:
        attenuation = max(0.0, 1.0 - (nearest_distance_km / 300.0))
        base       += (nearest_magnitude / 8.0) * 40.0 * attenuation

    if recent_events >= 5:    base += 10.0
    elif recent_events >= 2:  base += 5.0

    return round(min(base, 99.0), 1)


def _compute_risk_horizon(base_flood_pct: float, hourly_precip: list[float]) -> list[float]:
    horizon, cumulative = [], 0.0
    for precip in hourly_precip[:24]:
        cumulative += precip
        immediate   = min(precip / 20.0, 1.0) * 15.0
        saturation  = min(cumulative / 100.0, 1.0) * 10.0
        hour_risk   = base_flood_pct + immediate + saturation
        if precip < 1.0:
            hour_risk = max(hour_risk - 1.5, base_flood_pct * 0.85)
        horizon.append(round(min(max(hour_risk, 1.0), 99.0), 1))
    while len(horizon) < 24:
        horizon.append(round(base_flood_pct, 1))
    return horizon


def _delta(current: float, previous: float) -> tuple[str, str]:
    diff = round(current - previous, 1)
    if diff > 0:   return f"+{diff}%", "up"
    if diff < 0:   return f"{diff}%", "down"
    return "0.0%", "stable"


def _risk_label(pct: float) -> str:
    if pct >= 75: return "Very High"
    if pct >= 50: return "High"
    if pct >= 25: return "Medium"
    return "Low"


def _classify_flood(probability: float) -> tuple[str, str]:
    if probability >= 85: return "Very High", "FLOOD EXPECTED"
    if probability >= 60: return "High",      "FLOOD LIKELY"
    if probability >= 35: return "Medium",    "FLOOD POSSIBLE"
    return "Low", "NO FLOOD EXPECTED"


# Schema


class LocationRequest(BaseModel):
    latitude:  float = Field(..., ge=6.0,  le=37.0)
    longitude: float = Field(..., ge=68.0, le=97.0)


class OverlayRisk(BaseModel):
    percentage: float
    delta:      str
    trend:      str
    risk_level: str


class OverlayResponse(BaseModel):
    flood:     OverlayRisk
    landslide: OverlayRisk
    seismic:   OverlayRisk


class RiskHorizon(BaseModel):
    peak_percentage: float
    hourly:          list[float]


class PredictionResponse(BaseModel):
    flood_risk_percentage: float
    risk_level:            str
    prediction:            str
    overlay:               OverlayResponse
    risk_horizon_24h:      RiskHorizon
    features:              dict
    feature_importance:    dict
    seismic_data:          dict
    data_sources:          dict



# Endpoints


@router.get("/health")
def prediction_health():
    return {"status": "healthy", "model": MODEL_PATH.name, "version": "3.0.0"}


@router.post("/predict", response_model=PredictionResponse)
async def predict(req: LocationRequest):
    lat, lon = req.latitude, req.longitude
    now      = datetime.now(timezone.utc)

    async with httpx.AsyncClient() as client:
        try:
            weather, elevation, river_dist, seismic_raw = await asyncio.gather(
                _fetch_weather(client, lat, lon),
                _fetch_elevation(client, lat, lon),
                _fetch_river_distance(client, lat, lon),
                _fetch_seismic(client, lat, lon),
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Upstream API error: {exc}")

        slope = await _fetch_slope(client, lat, lon, elevation)

    soil_drainage    = _grid_lookup(_SOIL_DRAINAGE_GRID,      lat, lon, default=2)
    pop_density      = _grid_lookup(_POPULATION_DENSITY_GRID, lat, lon, default=500.0)
    flood_count      = _grid_lookup(_HISTORICAL_FLOOD_GRID,   lat, lon, default=3)
    zone_factor      = _grid_lookup(_SEISMIC_ZONE_GRID,       lat, lon, default=0.2)
    landslide_base   = _grid_lookup(_LANDSLIDE_BASE_GRID,     lat, lon, default=0.15)
    season           = _is_flood_season(now.month)
    days_since_flood = 180 if season else 365

    feature_df = pd.DataFrame([[
        weather["rainfall_24h_mm"],
        weather["rainfall_7d_mm"],
        weather["rainfall_30d_mm"],
        weather["humidity_pct"],
        weather["temperature_c"],
        river_dist,
        elevation,
        slope,
        soil_drainage,
        pop_density,
        flood_count,
        days_since_flood,
        season,
        weather["water_level_percentile"],
    ]], columns=_model.feature_names_in_)

    proba     = _model.predict_proba(feature_df)[0]
    classes   = list(_model.classes_)
    flood_idx = classes.index(1) if 1 in classes else 1
    flood_pct = round(float(proba[flood_idx]) * 100, 2)

    risk_level, prediction = _classify_flood(flood_pct)

    landslide_pct = _compute_landslide_risk(
        landslide_base, weather["rainfall_24h_mm"], weather["rainfall_7d_mm"],
        slope, soil_drainage, elevation,
    )

    seismic_pct = _compute_seismic_risk(
        zone_factor, seismic_raw["nearest_magnitude"],
        seismic_raw["nearest_distance_km"], seismic_raw["events"],
    )

    hourly_risks = _compute_risk_horizon(flood_pct, weather["hourly_precip_forecast"])
    peak_pct     = round(max(hourly_risks), 1)
    prior_avg    = round(sum(hourly_risks[:6]) / 6, 1) if len(hourly_risks) >= 6 else flood_pct

    flood_delta,     flood_trend     = _delta(flood_pct,     prior_avg)
    landslide_delta, landslide_trend = _delta(landslide_pct, landslide_base * 100)
    seismic_delta,   seismic_trend   = _delta(seismic_pct,   zone_factor * 40.0)

    importance = {
        k.replace("_", " ").title(): round(v, 1)
        for k, v in _FEATURE_IMPORTANCE.items()
    }

    return PredictionResponse(
        flood_risk_percentage = flood_pct,
        risk_level            = risk_level,
        prediction            = prediction,
        overlay = OverlayResponse(
            flood     = OverlayRisk(percentage=flood_pct,     delta=flood_delta,     trend=flood_trend,     risk_level=risk_level),
            landslide = OverlayRisk(percentage=landslide_pct, delta=landslide_delta, trend=landslide_trend, risk_level=_risk_label(landslide_pct)),
            seismic   = OverlayRisk(percentage=seismic_pct,   delta=seismic_delta,   trend=seismic_trend,   risk_level=_risk_label(seismic_pct)),
        ),
        risk_horizon_24h = RiskHorizon(peak_percentage=peak_pct, hourly=hourly_risks),
        features = {
            "rainfall_24h_mm":             weather["rainfall_24h_mm"],
            "rainfall_7d_mm":              weather["rainfall_7d_mm"],
            "rainfall_30d_mm":             weather["rainfall_30d_mm"],
            "humidity_pct":                weather["humidity_pct"],
            "temperature_c":               weather["temperature_c"],
            "distance_to_river_km":        river_dist,
            "elevation_m":                 elevation,
            "slope_degree":                slope,
            "soil_drainage_index":         soil_drainage,
            "population_density":          pop_density,
            "historical_flood_count_10km": flood_count,
            "days_since_last_flood":       days_since_flood,
            "flood_season":                season,
            "water_level_percentile":      weather["water_level_percentile"],
        },
        feature_importance = importance,
        seismic_data       = seismic_raw,
        data_sources = {
            "flood_model":     "Trained RandomForest — flood_prediction_model_imd_enhanced.pkl",
            "landslide_model": "Rule-based — GSI hazard maps + NDMA rainfall thresholds (~65%)",
            "seismic_model":   "BIS IS1893:2016 zone map + USGS live earthquake API (~70%)",
            "weather":         "Open-Meteo — free, no API key",
            "elevation_slope": "Open-Meteo Elevation API — free, no API key",
            "river_distance":  "OpenStreetMap Overpass API — free, no API key",
            "earthquake_data": "USGS FDSN Event API — free, no API key",
        },
    )
