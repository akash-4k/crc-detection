"""
Database Service for Patient Data Storage
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional
import uuid

class DatabaseService:
    def __init__(self, data_file: str = "data/patient_records.json"):
        self.data_file = data_file
        self.ensure_data_directory()
        self.load_data()
    
    def ensure_data_directory(self):
        """Ensure the data directory exists"""
        os.makedirs(os.path.dirname(self.data_file), exist_ok=True)
    
    def load_data(self):
        """Load existing data from file"""
        try:
            if os.path.exists(self.data_file):
                with open(self.data_file, 'r', encoding='utf-8') as f:
                    self.data = json.load(f)
            else:
                self.data = {"records": []}
                self.save_data()
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            self.data = {"records": []}
    
    def save_data(self):
        """Save data to file"""
        try:
            with open(self.data_file, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"❌ Error saving data: {e}")
    
    def add_record(self, patient_name: str, patient_age: str, patient_sex: str, 
                   prediction_result: Dict, image_filename: str = None) -> str:
        """Add a new patient record"""
        record = {
            "id": str(uuid.uuid4()),
            "patient_name": patient_name,
            "patient_age": patient_age,
            "patient_sex": patient_sex,
            "prediction_result": prediction_result,
            "image_filename": image_filename,
            "timestamp": datetime.now().isoformat(),
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        self.data["records"].append(record)
        self.save_data()
        return record["id"]
    
    def get_all_records(self) -> List[Dict]:
        """Get all patient records"""
        return self.data["records"]
    
    def get_record_by_id(self, record_id: str) -> Optional[Dict]:
        """Get a specific record by ID"""
        for record in self.data["records"]:
            if record["id"] == record_id:
                return record
        return None
    
    def search_records(self, query: str) -> List[Dict]:
        """Search records by patient name or ID"""
        query = query.lower()
        results = []
        
        for record in self.data["records"]:
            if (query in record["patient_name"].lower() or 
                query in record["id"] or
                query in record["patient_age"]):
                results.append(record)
        
        return results
    
    def delete_record(self, record_id: str) -> bool:
        """Delete a record by ID"""
        for i, record in enumerate(self.data["records"]):
            if record["id"] == record_id:
                del self.data["records"][i]
                self.save_data()
                return True
        return False
    
    def get_statistics(self) -> Dict:
        """Get database statistics"""
        total_records = len(self.data["records"])
        cancer_cases = sum(1 for r in self.data["records"] 
                          if r["prediction_result"].get("prediction") == "Cancer Detected")
        
        return {
            "total_records": total_records,
            "cancer_cases": cancer_cases,
            "normal_cases": total_records - cancer_cases,
            "cancer_percentage": round((cancer_cases / total_records * 100), 1) if total_records > 0 else 0
        }

# Global database instance
db_service = DatabaseService()
