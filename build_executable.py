#!/usr/bin/env python3
"""
Script to build a standalone executable of the car ball game.
Requires: pip install pyinstaller
"""

import subprocess
import sys
import os

def build_executable():
    """Build a standalone executable using PyInstaller."""
    
    # Check if PyInstaller is installed
    try:
        import PyInstaller
    except ImportError:
        print("PyInstaller not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])
    
    # Build the executable
    cmd = [
        "pyinstaller",
        "--onefile",  # Create a single executable file
        "--windowed",  # Don't show console window (remove this if you want to see debug output)
        "--name=CarBallGame",
        "main.py"
    ]
    
    print("Building executable...")
    subprocess.check_call(cmd)
    print("Executable created in 'dist' folder!")

if __name__ == "__main__":
    build_executable()
