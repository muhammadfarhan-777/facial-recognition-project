from fastapi import APIRouter, Request

from backend.schemas.responses import HealthResponse


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    service = request.app.state.model_service
    model_loaded = service.is_loaded
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        device=str(service.device),
        model_error=service.load_error,
    )
