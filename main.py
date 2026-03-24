"""
Main Entry Point for Cancer Detection Application
"""

import sys
import os

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.app import app

if __name__ == "__main__":
    import uvicorn
    
    print("🔬 Starting Cancer Detection Web App...")
    print("📁 Available at: http://127.0.0.1:8001")
    print("🚀 Ready to analyze images!")
    
    uvicorn.run(app, host="127.0.0.1", port=8001)
