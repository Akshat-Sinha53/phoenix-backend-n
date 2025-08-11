#!/usr/bin/env python3
"""
Phoenix Audio Intelligence Platform Launcher
Simple script to start the application in different modes
"""

import sys
import subprocess
import argparse
from pathlib import Path
import webbrowser
import time
import threading

PROJECT_DIR = Path(__file__).parent

def launch_streamlit():
    """Launch Streamlit app"""
    print("🚀 Starting Phoenix Streamlit App...")
    print("📱 Access at: http://localhost:8501")
    
    cmd = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless=true"]
    subprocess.run(cmd, cwd=PROJECT_DIR)

def launch_api():
    """Launch FastAPI server"""
    print("🚀 Starting Phoenix API Server...")
    print("📖 API Docs: http://localhost:8000/docs")
    print("🔍 Health Check: http://localhost:8000/health")
    
    cmd = [sys.executable, "frontend_integration.py"]
    subprocess.run(cmd, cwd=PROJECT_DIR)

def launch_both():
    """Launch both Streamlit and API server"""
    print("🚀 Starting Phoenix Platform (Streamlit + API)...")
    print("📱 Streamlit App: http://localhost:8501")
    print("📖 API Server: http://localhost:8000/docs")
    
    # Start API server in background
    api_thread = threading.Thread(target=launch_api, daemon=True)
    api_thread.start()
    
    # Wait a moment for API to start
    time.sleep(3)
    
    # Start Streamlit
    launch_streamlit()

def open_browser():
    """Open browser after delay"""
    time.sleep(5)  # Wait for servers to start
    webbrowser.open("http://localhost:8501")

def main():
    parser = argparse.ArgumentParser(description="Phoenix Audio Intelligence Platform Launcher")
    parser.add_argument(
        "mode",
        choices=["streamlit", "api", "both"],
        nargs="?",
        default="streamlit",
        help="Launch mode (default: streamlit)"
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Open browser automatically"
    )
    
    args = parser.parse_args()
    
    print(f"""
╔══════════════════════════════════════════════════╗
║            🎙️ Phoenix Audio Intelligence         ║
║              Real-time Audio Analysis             ║
╚══════════════════════════════════════════════════╝

Starting in {args.mode.upper()} mode...
""")
    
    # Open browser if requested
    if args.browser:
        browser_thread = threading.Thread(target=open_browser, daemon=True)
        browser_thread.start()
    
    # Launch based on mode
    if args.mode == "streamlit":
        launch_streamlit()
    elif args.mode == "api":
        launch_api()
    elif args.mode == "both":
        launch_both()

if __name__ == "__main__":
    main()
