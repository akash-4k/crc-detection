"""
Database API Endpoints for Patient Data Management
"""

from fastapi import File, UploadFile, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from datetime import datetime
from typing import Dict, List, Optional

from src.services.auth_service import validate_session
from src.services.database_service import db_service


def setup_database_routes(app):
    
    @app.post('/save-record')
    async def save_patient_record(
        request: Request,
        patient_name: str = Form(...),
        patient_age: str = Form(...),
        patient_sex: str = Form(...),
        prediction_result: str = Form(...),
        image_filename: str = Form(None)
    ):
        """Save patient analysis record to database"""
        # Check if doctor is authenticated
        session = validate_session(request)
        if not session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        try:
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
                "message": "Patient record saved successfully"
            }
            
        except Exception as e:
            return {"success": False, "error": f"Error saving record: {str(e)}"}
    
    @app.get('/api/records')
    async def get_all_records(request: Request):
        """Get all patient records"""
        # Check if doctor is authenticated
        session = validate_session(request)
        if not session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        try:
            records = db_service.get_all_records()
            return {
                "success": True,
                "records": records,
                "total": len(records)
            }
        except Exception as e:
            return {"success": False, "error": f"Error fetching records: {str(e)}"}
    
    @app.get('/api/records/{record_id}')
    async def get_record(record_id: str, request: Request):
        """Get a specific patient record"""
        # Check if doctor is authenticated
        session = validate_session(request)
        if not session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        try:
            record = db_service.get_record_by_id(record_id)
            if record:
                return {"success": True, "record": record}
            else:
                return {"success": False, "error": "Record not found"}
        except Exception as e:
            return {"success": False, "error": f"Error fetching record: {str(e)}"}
    
    @app.delete('/api/records/{record_id}')
    async def delete_record(record_id: str, request: Request):
        """Delete a patient record"""
        # Check if doctor is authenticated
        session = validate_session(request)
        if not session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        try:
            success = db_service.delete_record(record_id)
            if success:
                return {"success": True, "message": "Record deleted successfully"}
            else:
                return {"success": False, "error": "Record not found"}
        except Exception as e:
            return {"success": False, "error": f"Error deleting record: {str(e)}"}
    
    @app.get('/api/search')
    async def search_records(query: str, request: Request):
        """Search patient records"""
        # Check if doctor is authenticated
        session = validate_session(request)
        if not session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        try:
            records = db_service.search_records(query)
            return {
                "success": True,
                "records": records,
                "total": len(records),
                "query": query
            }
        except Exception as e:
            return {"success": False, "error": f"Error searching records: {str(e)}"}
    
    @app.get('/api/statistics')
    async def get_statistics(request: Request):
        """Get database statistics"""
        # Check if doctor is authenticated
        session = validate_session(request)
        if not session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        try:
            stats = db_service.get_statistics()
            return {"success": True, "statistics": stats}
        except Exception as e:
            return {"success": False, "error": f"Error fetching statistics: {str(e)}"}
