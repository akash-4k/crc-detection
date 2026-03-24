"""
Prediction API Endpoints
"""

from fastapi import File, UploadFile, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from datetime import datetime
from typing import Dict, List

from src.services.auth_service import validate_session
from src.services.prediction_service import get_prediction_function
from src.services.heatmap_service import generate_visualization
from src.utils.image_utils import read_image, validate_image_format


# Global storage for patient analyses (in production, use database)
patient_analyses: List[Dict] = []


def setup_prediction_routes(app, models, prediction_type="simple"):
    """Setup prediction routes with models"""
    
    cnn_model, msvit_model, msvit_device, gnn_model, gnn_data, clinical_df, gnn_device = models
    prediction_function = get_prediction_function(prediction_type)
    
    @app.post('/predict')
    async def predict_cancer(
        request: Request, 
        file: UploadFile = File(...), 
        patient_name: str = Form(...), 
        patient_age: str = Form(...)
    ):
        """Predict cancer for uploaded image with patient and doctor tracking"""
        # Check if doctor is authenticated
        session = validate_session(request)
        if not session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        # Validate image format
        if not validate_image_format(file.filename):
            return {"result": "Image must be jpeg, jpg, png, tif, or tiff format!"}
        
        try:
            doctor_id = session["doctor_id"]
            doctor_name = session["doctor_name"]
            
            image = read_image(await file.read())
            prediction_result = prediction_function(
                image, patient_name, patient_age, 
                cnn_model, msvit_model, msvit_device, 
                gnn_model, gnn_data, clinical_df, gnn_device
            )
            
            # Store analysis record
            analysis_record = {
                "id": len(patient_analyses) + 1,
                "patient_name": patient_name,
                "patient_age": patient_age,
                "doctor_id": doctor_id,
                "doctor_name": doctor_name,
                "prediction": prediction_result.get("prediction", "Unknown"),
                "timestamp": datetime.now().isoformat(),
                "image_filename": file.filename
            }
            
            patient_analyses.append(analysis_record)
            
            # Return comprehensive response
            return prediction_result
            
        except Exception as e:
            return {"result": f"Error processing image: {str(e)}"}

    @app.post('/save-analysis')
    async def save_analysis_record(
        request: Request,
        patient_name: str = Form(...),
        patient_age: str = Form(...),
        patient_sex: str = Form(...),
        prediction_result: str = Form(...),
        image_filename: str = Form(None)
    ):
        """Save analysis record to database"""
        # Check if doctor is authenticated
        session = validate_session(request)
        if not session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        try:
            from src.services.database_service import db_service
            import json
            
            prediction_data = json.loads(prediction_result)
            
            record_id = db_service.add_record(
                patient_name=patient_name,
                patient_age=patient_age,
                patient_sex=patient_sex,
                prediction_result=prediction_data,
                image_filename=image_filename
            )
            
            return {
                "success": True,
                "record_id": record_id,
                "message": "Analysis record saved successfully"
            }
            
        except Exception as e:
            return {"success": False, "error": f"Error saving record: {str(e)}"}

    @app.post('/heatmap')
    async def generate_heatmap(
        request: Request, 
        file: UploadFile = File(...)
    ):
        """Generate heatmap visualization for uploaded image"""
        # Check if doctor is authenticated
        session = validate_session(request)
        if not session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        # Validate image format
        if not validate_image_format(file.filename):
            return {"error": "Image must be jpeg, jpg, png, tif, or tiff format!"}
        
        try:
            # Read and process image
            image = read_image(await file.read())
            prediction = prediction_function(
                image, "patient", "65", 
                cnn_model, msvit_model, msvit_device, 
                gnn_model, gnn_data, clinical_df, gnn_device
            )
            
            # Generate visualization with heatmap
            visualization = generate_visualization(image, prediction, cnn_model)
            
            if visualization:
                return {
                    "success": True,
                    "visualization": visualization
                }
            else:
                return {
                    "success": False,
                    "error": "Failed to generate heatmap"
                }
                
        except Exception as e:
            return {"success": False, "error": f"Error generating heatmap: {str(e)}"}

    @app.get("/api/analyses")
    async def get_analyses(request: Request):
        """Get all patient analyses"""
        session = validate_session(request)
        if not session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        return {"analyses": patient_analyses}
    
    return patient_analyses
