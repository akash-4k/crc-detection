"""
Main FastAPI Application for Cancer Detection
"""

from fastapi import FastAPI
from starlette.middleware.sessions import SessionMiddleware
import uvicorn

# Import models
from src.models.cnn_model import load_colon_model
from src.models.msvit_model import load_msvit_model
from src.models.gnn_model import load_gnn_model

# Import API routes
from src.api.auth import setup_auth_routes
from src.api.predict import setup_prediction_routes
from src.api.database import setup_database_routes


def create_app():
    """Create and configure the FastAPI application"""
    app = FastAPI(
        title="Cancer Detection API",
        description="AI-powered colorectal cancer detection with heatmap visualization",
        version="2.0.0"
    )

    # Add session middleware
    app.add_middleware(SessionMiddleware, secret_key="your-secret-key-change-in-production", 
                       session_cookie="oncoscan_session", 
                       max_age=3600,  # 1 hour
                       same_site="lax")

    # Load models
    print("🔄 Loading models...")
    colon_model = load_colon_model()
    msvit_model, msvit_device = load_msvit_model()
    gnn_model, gnn_data, clinical_df, gnn_device = load_gnn_model()
    
    # Package models for routes
    models = (colon_model, msvit_model, msvit_device, gnn_model, gnn_data, clinical_df, gnn_device)
    
    # Setup routes
    setup_auth_routes(app)
    patient_analyses = setup_prediction_routes(app, models, prediction_type="simple")
    setup_database_routes(app)
    
    print("✅ Application setup complete!")
    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    print("🔬 Starting Cancer Detection Web App...")
    print("📁 Available at: http://127.0.0.1:8000")
    print("🚀 Ready to analyze images!")
    
    uvicorn.run(app, host="127.0.0.1", port=8000)
