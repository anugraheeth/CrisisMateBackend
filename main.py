from fastapi import FastAPI
from routers.adminRouter import router as adminRouter
from routers.detection import router as detection_router
from routers.predictionRouter import router as prediction_router
from routers.rescueTeamRouter import router as rescue_team_router
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(
    title="Disaster Detection API",
    description="Detects disasters (flood, fire, accident) from uploaded images, stores confirmed detections, and dispatches rescue teams.",
    version="1.0.3",
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",  # Vite default dev server
        "http://localhost:5174",  # Alternative Vite port
        "http://localhost:3000",  # Common React port
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, PUT, DELETE, etc.)
    allow_headers=["*"],  # Allows all headers including Authorization
)

# Mount routers
app.include_router(detection_router)
app.include_router(adminRouter)
app.include_router(rescue_team_router)
app.include_router(prediction_router)


@app.get("/health")
async def health_check():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
