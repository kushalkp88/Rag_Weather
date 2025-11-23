#!/usr/bin/env python3
"""
Entry point for the Neuradynamics Streamlit app.
Run with: streamlit run app.py
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import and run the streamlit app
from neuradynamics.ui.streamlit_app import main

if __name__ == "__main__":
    main()
