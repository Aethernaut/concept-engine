from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import projects, users

app = FastAPI(
    title="Concept Engine API",
    description="API for managing concept engine projects",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(projects.router, prefix="/api/v1", tags=["projects"])
app.include_router(users.router, prefix="/api/v1", tags=["users"])

@app.get("/")
async def root():
    """Root endpoint that redirects to API documentation."""
    return {"message": "Welcome to Concept Engine API. Visit /docs for API documentation."}


@app.get("/health")
async def health_check():
    """
    Health check endpoint for the Concept Engine service.
    Returns service status for backend polling.
    """
    return {
        "status": "ok",
        "service": "concept-engine",
        "version": "1.0.0"
    } 