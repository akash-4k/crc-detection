"""
Authentication Service for Doctor Login with Permanent Registration
"""

import secrets
import json
import hashlib
from typing import Dict, Optional
import os


# File paths for persistent storage
DOCTORS_FILE = "data/doctors.json"
SESSIONS_FILE = "data/sessions.json"


def ensure_data_directory():
    """Ensure data directory exists"""
    os.makedirs("data", exist_ok=True)


def load_doctors() -> Dict:
    """Load doctors from file or create default"""
    ensure_data_directory()
    
    if os.path.exists(DOCTORS_FILE):
        try:
            with open(DOCTORS_FILE, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading doctors file: {e}")
    
    # Default doctors if file doesn't exist
    default_doctors = {
        "dr_smith": {
            "password_hash": hash_password("password123"),
            "name": "Dr. Smith",
            "specialty": "Oncology",
            "department": "Cancer Detection",
            "email": "dr.smith@hospital.com"
        },
        "dr_jones": {
            "password_hash": hash_password("password456"),
            "name": "Dr. Jones", 
            "specialty": "Oncology",
            "department": "Cancer Detection",
            "email": "dr.jones@hospital.com"
        }
    }
    
    save_doctors(default_doctors)
    return default_doctors


def save_doctors(doctors: Dict):
    """Save doctors to file"""
    ensure_data_directory()
    try:
        with open(DOCTORS_FILE, 'w') as f:
            json.dump(doctors, f, indent=2)
        print(f"✅ Saved {len(doctors)} doctors to database")
    except Exception as e:
        print(f"Error saving doctors file: {e}")


def hash_password(password: str) -> str:
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password: str, password_hash: str) -> bool:
    """Verify password against hash"""
    return hash_password(password) == password_hash


def register_doctor(username: str, password: str, name: str, email: str, specialty: str = "Oncology") -> Dict:
    """Register a new doctor permanently"""
    doctors = load_doctors()
    
    # Check if username already exists
    if username in doctors:
        return {"success": False, "message": "Username already exists"}
    
    # Validate input
    if not username or not password or not name or not email:
        return {"success": False, "message": "All fields are required"}
    
    if len(username) < 3:
        return {"success": False, "message": "Username must be at least 3 characters"}
    
    if len(password) < 6:
        return {"success": False, "message": "Password must be at least 6 characters"}
    
    # Create new doctor account
    doctors[username] = {
        "password_hash": hash_password(password),
        "name": name,
        "specialty": specialty,
        "department": "Cancer Detection",
        "email": email,
        "created_at": str(secrets.token_hex(8))  # Simple timestamp
    }
    
    # Save to file
    save_doctors(doctors)
    
    print(f"✅ New doctor registered: {username} ({name})")
    
    return {
        "success": True, 
        "message": "Account created successfully! You can now sign in.",
        "doctor_info": get_doctor_info(username)
    }


def verify_doctor(username_or_email: str, password: str) -> bool:
    """Verify doctor credentials using username or email"""
    doctors = load_doctors()
    
    # Try to find user by username first
    if username_or_email in doctors:
        return verify_password(password, doctors[username_or_email]["password_hash"])
    
    # If not found by username, try to find by email
    for username, doctor_data in doctors.items():
        if doctor_data.get("email", "").lower() == username_or_email.lower():
            return verify_password(password, doctor_data["password_hash"])
    
    return False


def create_session(username_or_email: str) -> str:
    """Create a new session for authenticated doctor"""
    session_id = secrets.token_hex(16)
    
    # Load existing sessions
    sessions = load_sessions()
    
    # Find the actual username (handle email login)
    doctors = load_doctors()
    actual_username = username_or_email
    
    # If input is email, find the corresponding username
    if username_or_email not in doctors:
        for username, doctor_data in doctors.items():
            if doctor_data.get("email", "").lower() == username_or_email.lower():
                actual_username = username
                break
    
    # Add new session
    sessions[session_id] = {
        "username": actual_username,
        "doctor_id": actual_username,
        "doctor_name": doctors[actual_username]["name"],
        "created_at": str(secrets.token_hex(8))
    }
    
    # Save sessions
    save_sessions(sessions)
    
    return session_id


def load_sessions() -> Dict:
    """Load sessions from file"""
    ensure_data_directory()
    
    if os.path.exists(SESSIONS_FILE):
        try:
            with open(SESSIONS_FILE, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading sessions file: {e}")
    
    return {}


def save_sessions(sessions: Dict):
    """Save sessions to file"""
    ensure_data_directory()
    try:
        with open(SESSIONS_FILE, 'w') as f:
            json.dump(sessions, f, indent=2)
    except Exception as e:
        print(f"Error saving sessions file: {e}")


def get_session(session_id: str) -> Optional[Dict]:
    """Get session data"""
    sessions = load_sessions()
    return sessions.get(session_id)


def destroy_session(session_id: str) -> bool:
    """Destroy a session"""
    sessions = load_sessions()
    
    if session_id in sessions:
        del sessions[session_id]
        save_sessions(sessions)
        return True
    
    return False


def validate_session(request) -> Optional[Dict]:
    """Validate session from request"""
    if hasattr(request, 'session') and "doctor_id" in request.session:
        return {
            "doctor_id": request.session["doctor_id"],
            "doctor_name": request.session.get("doctor_name", "Unknown")
        }
    return None


def get_doctor_info(username_or_email: str) -> Dict:
    """Get doctor information using username or email"""
    doctors = load_doctors()
    
    # Try to find by username first
    if username_or_email in doctors:
        doctor = doctors[username_or_email]
        return {
            "id": username_or_email,
            "name": doctor["name"],
            "specialty": doctor.get("specialty", "Oncology"),
            "department": doctor.get("department", "Cancer Detection"),
            "email": doctor.get("email", "")
        }
    
    # If not found by username, try to find by email
    for username, doctor_data in doctors.items():
        if doctor_data.get("email", "").lower() == username_or_email.lower():
            return {
                "id": username,
                "name": doctor_data["name"],
                "specialty": doctor_data.get("specialty", "Oncology"),
                "department": doctor_data.get("department", "Cancer Detection"),
                "email": doctor_data.get("email", "")
            }
    
    return {}


def is_authenticated(request) -> bool:
    """Check if request is authenticated"""
    return validate_session(request) is not None


def get_all_doctors() -> Dict:
    """Get all registered doctors (for admin purposes)"""
    return load_doctors()


def delete_doctor(username: str) -> Dict:
    """Delete a doctor account"""
    doctors = load_doctors()
    
    if username in doctors:
        del doctors[username]
        save_doctors(doctors)
        return {"success": True, "message": "Doctor account deleted successfully"}
    
    return {"success": False, "message": "Doctor not found"}
