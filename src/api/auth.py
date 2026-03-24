"""
Authentication API Endpoints with Permanent Registration
"""

from fastapi import Request, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware

from src.services.auth_service import (
    verify_doctor, get_doctor_info, register_doctor, 
    get_all_doctors, delete_doctor
)


def setup_auth_routes(app):
    """Setup authentication routes"""
    
    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request):
        """Serve login page"""
        try:
            with open('templates/oncoscan.html', 'r', encoding='utf-8') as f:
                html_content = f.read()
            return HTMLResponse(content=html_content)
        except FileNotFoundError:
            return HTMLResponse(content="<h1>Error: login.html not found</h1>", status_code=404)

    @app.post("/login")
    async def login(request: Request, username: str = Form(...), password: str = Form(...)):
        """Handle doctor login"""
        print(f"Login attempt for: {username}")
        if verify_doctor(username, password):
            # Set session
            doctor_info = get_doctor_info(username)
            request.session["doctor_id"] = doctor_info["id"]
            request.session["doctor_name"] = doctor_info["name"]
            print(f"Session set: doctor_id={doctor_info['id']}, doctor_name={doctor_info['name']}")
            print(f"Full session after login: {dict(request.session)}")
            
            # Return success response for AJAX
            return {"success": True, "message": "Login successful"}
        else:
            print("Login failed: invalid credentials")
            return {"success": False, "message": "Invalid username/email or password"}

    @app.post("/register")
    async def register(
        request: Request, 
        username: str = Form(...), 
        password: str = Form(...),
        name: str = Form(...),
        email: str = Form(...),
        specialty: str = Form("Oncology")
    ):
        """Handle doctor registration"""
        result = register_doctor(username, password, name, email, specialty)
        
        if result["success"]:
            # Auto-login after successful registration
            request.session["doctor_id"] = username
            request.session["doctor_name"] = name
            
        return result

    @app.get("/dashboard")
    async def dashboard(request: Request):
        """Serve dashboard page"""
        if "doctor_id" not in request.session:
            return RedirectResponse(url="/")
        
        try:
            with open('templates/oncoscan.html', 'r', encoding='utf-8') as f:
                html_content = f.read()
            return HTMLResponse(content=html_content)
        except FileNotFoundError:
            return HTMLResponse(content="<h1>Error: dashboard.html not found</h1>", status_code=404)

    @app.get("/oncoscan")
    async def oncoscan(request: Request):
        """Serve oncoscan analysis page"""
        print(f"Session data in oncoscan: {dict(request.session)}")
        if "doctor_id" not in request.session or not request.session.get("doctor_id"):
            print("No doctor_id in session, redirecting to login")
            return RedirectResponse(url="/")
        
        try:
            with open('templates/oncoscan.html', 'r', encoding='utf-8') as f:
                html_content = f.read()
            return HTMLResponse(content=html_content)
        except FileNotFoundError:
            return HTMLResponse(content="<h1>Error: oncoscan.html not found</h1>", status_code=404)

    @app.get("/records")
    async def records(request: Request):
        """Serve records management page"""
        print(f"Session data in records: {dict(request.session)}")
        if "doctor_id" not in request.session or not request.session.get("doctor_id"):
            print("No doctor_id in session, redirecting to login")
            return RedirectResponse(url="/")
        
        try:
            with open('templates/records.html', 'r', encoding='utf-8') as f:
                html_content = f.read()
            return HTMLResponse(content=html_content)
        except FileNotFoundError:
            return HTMLResponse(content="<h1>Error: records.html not found</h1>", status_code=404)

    @app.get("/api/doctor-info")
    async def get_doctor_info_endpoint(request: Request):
        """Get current doctor information"""
        if "doctor_id" not in request.session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        doctor_id = request.session["doctor_id"]
        doctor_name = request.session.get("doctor_name", "Unknown")
        
        return {
            "doctor_id": doctor_id,
            "doctor_name": doctor_name,
            "specialty": "Oncology",
            "department": "Cancer Detection"
        }

    @app.get("/api/doctors")
    async def get_all_doctors_endpoint(request: Request):
        """Get all registered doctors (admin endpoint)"""
        if "doctor_id" not in request.session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        doctors = get_all_doctors()
        
        # Remove password hashes for security
        safe_doctors = {}
        for username, data in doctors.items():
            safe_doctors[username] = {
                "name": data.get("name", ""),
                "specialty": data.get("specialty", ""),
                "department": data.get("department", ""),
                "email": data.get("email", ""),
                "created_at": data.get("created_at", "")
            }
        
        return {"doctors": safe_doctors}

    @app.delete("/api/doctors/{username}")
    async def delete_doctor_endpoint(request: Request, username: str):
        """Delete a doctor account (admin endpoint)"""
        if "doctor_id" not in request.session:
            raise HTTPException(status_code=401, detail="Not authenticated")
        
        # Prevent self-deletion
        if username == request.session["doctor_id"]:
            return {"success": False, "message": "Cannot delete your own account"}
        
        result = delete_doctor(username)
        return result

    @app.get("/logout")
    async def logout(request: Request):
        """Handle doctor logout"""
        request.session.clear()
        return RedirectResponse(url="/")
