#!/usr/bin/env python3
"""
NEXUS AI - Quick Start
========================
Run this file to start NEXUS AI.

Usage:
    python run.py
"""

import sys
import os

# Ensure we're in the right directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Check Python version
if sys.version_info < (3, 8):
    print("❌ NEXUS AI requires Python 3.8 or higher")
    print(f"   You have Python {sys.version}")
    sys.exit(1)

# Check dependencies
missing = []
try:
    import flask
except ImportError:
    missing.append('flask')

try:
    import yaml
except ImportError:
    missing.append('pyyaml')

try:
    import numpy
except ImportError:
    missing.append('numpy')

try:
    import requests
except ImportError:
    missing.append('requests')

if missing:
    print("❌ Missing dependencies. Install with:")
    print(f"   pip install {' '.join(missing)}")
    print("\n   Or install all at once:")
    print("   pip install -r requirements.txt")
    sys.exit(1)

# Start NEXUS
print("""
╔══════════════════════════════════════════════╗
║                                              ║
║          🧠  NEXUS AI v1.0                   ║
║     Self-Learning Knowledge Engine           ║
║                                              ║
║  • Continuous Wikipedia learning             ║
║  • Graph-based reasoning with proofs         ║
║  • 100% local & private                      ║
║  • No cloud, no data collection              ║
║                                              ║
╚══════════════════════════════════════════════╝
""")

from ui.app import run_app
run_app()