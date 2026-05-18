#!/usr/bin/env python3
"""Setup script for development environment."""

import subprocess
import sys
import os


def main():
    print("Setting up Faseeh development environment...")
    
    # Create virtual environment
    if not os.path.exists(".venv"):
        subprocess.run([sys.executable, "-m", "venv", ".venv"])
        print("Created virtual environment")
    
    # Determine pip path
    pip = ".venv/bin/pip" if os.name == "posix" else ".venv\\Scripts\\pip.exe"
    
    # Install package in development mode
    subprocess.run([pip, "install", "-e", ".[dev,training]"])
    print("Installed package with dev dependencies")
    
    # Install pre-commit hooks
    try:
        subprocess.run([".venv/bin/pre-commit" if os.name == "posix" else ".venv\\Scripts\\pre-commit.exe", "install"])
        print("Installed pre-commit hooks")
    except FileNotFoundError:
        print("Pre-commit not available, skipping")
    
    # Create data directories
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/deduped", exist_ok=True)
    os.makedirs("data/corpus", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    print("\nSetup complete! Activate the environment and start developing:")
    if os.name == "posix":
        print("  source .venv/bin/activate")
    else:
        print("  .venv\\Scripts\\activate")


if __name__ == "__main__":
    main()
