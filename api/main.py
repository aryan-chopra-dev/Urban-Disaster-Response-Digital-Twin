from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routers import prediction, nlp, vision, simulation, agentic

app = FastAPI(
    title="Urban Disaster Response Digital Twin API",
    description="End-to-end Predictive and Prescriptive Intelligence API for Urban Disaster Management",
    version="2.0.0"
)

# Enable CORS for interactive Dashboard UI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(prediction.router)
app.include_router(nlp.router)
app.include_router(vision.router)
app.include_router(simulation.router)
app.include_router(agentic.router)


@app.get("/health", tags=["Health"])
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "Urban Disaster Twin API", "version": "2.0.0"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
