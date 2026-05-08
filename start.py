#!/usr/bin/env python3
"""
Easy launcher for DeepFake AI Detection Dashboard
Just run: python start.py
"""
import os
import sys
import subprocess
from pathlib import Path

def main():
    # Get project root
    project_root = Path(__file__).parent
    venv_path = project_root / "venv"
    
    # Determine Python executable
    if sys.platform == "win32":
        python_exe = venv_path / "Scripts" / "python.exe"
        pip_exe = venv_path / "Scripts" / "pip.exe"
    else:
        python_exe = venv_path / "bin" / "python"
        pip_exe = venv_path / "bin" / "pip"
    
    # Check if venv exists
    if not venv_path.exists():
        print("📦 Creating virtual environment...")
        subprocess.run([sys.executable, "-m", "venv", str(venv_path)], check=True)
        print("✅ Virtual environment created\n")
    
    # Install requirements
    print("📚 Installing dependencies...")
    subprocess.run([str(pip_exe), "install", "-r", "requirements.txt"], check=True)
    print("✅ Dependencies installed\n")
    
    # Start server
    print("🚀 Starting server...")
    print("📍 Open your browser: http://localhost:8000\n")
    print("Press Ctrl+C to stop\n")
    
    os.chdir(project_root / "api")
    subprocess.run([str(python_exe), "-m", "uvicorn", "app:app", "--reload", "--host", "0.0.0.0", "--port", "8000"])

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
