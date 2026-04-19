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
    
        
    uvicorn.run(app, host="127.0.0.1", port=8001, access_log=False)
