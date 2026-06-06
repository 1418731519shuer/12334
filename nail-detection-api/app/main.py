"""
Nail Detection API - Main Entry (Windows Compatible)
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api import hand_detection

app = FastAPI(
    title="Nail Detection API",
    description="Hand detection and 3D pose estimation API powered by WiLoR",
    version="1.0.0"
)

# CORS middleware for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(hand_detection.router, prefix="/api", tags=["Hand Detection"])


@app.get("/")
async def root():
    return {
        "message": "Nail Detection API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
