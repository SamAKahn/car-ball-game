#!/usr/bin/env python3
"""
Simple installation script for the Car Ball Game.
This script will set up the environment and install dependencies.
"""

import subprocess
import sys
import os
import platform

def install_game():
    """Install the car ball game and its dependencies."""
    
    print("🎮 Car Ball Game Installer")
    print("=" * 30)
    
    # Check Python version
    if sys.version_info < (3, 7):
        print("❌ Error: Python 3.7 or higher is required")
        print(f"   Current version: {sys.version}")
        return False
    
    print(f"✅ Python version: {sys.version.split()[0]}")
    
    # Create virtual environment
    print("\n📦 Creating virtual environment...")
    try:
        subprocess.check_call([sys.executable, "-m", "venv", "venv"])
        print("✅ Virtual environment created")
    except subprocess.CalledProcessError:
        print("❌ Failed to create virtual environment")
        return False
    
    # Determine activation script path
    if platform.system() == "Windows":
        activate_script = "venv\\Scripts\\activate"
        pip_path = "venv\\Scripts\\pip"
    else:
        activate_script = "venv/bin/activate"
        pip_path = "venv/bin/pip"
    
    # Install dependencies
    print("\n📚 Installing dependencies...")
    try:
        subprocess.check_call([pip_path, "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed")
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        return False
    
    print("\n🎉 Installation complete!")
    print("\nTo run the game:")
    if platform.system() == "Windows":
        print("   venv\\Scripts\\activate")
        print("   python main.py")
    else:
        print("   source venv/bin/activate")
        print("   python main.py")
    
    return True

if __name__ == "__main__":
    success = install_game()
    if not success:
        sys.exit(1)
