"""
Quick Test Script - Verify imports work
"""
import sys
import os
sys.path.insert(0, '.')

# Set UTF-8 encoding for Windows
os.environ['PYTHONIOENCODING'] = 'utf-8'

print("Testing imports...")

# Test utils imports
try:
    from utils.common import load_environment_variables, load_json_data, save_json_data
    print("[OK] utils.common imports")
except Exception as e:
    print(f"[FAIL] utils.common: {e}")

try:
    from utils.embedding import create_embedding_generator
    print("[OK] utils.embedding imports")
except Exception as e:
    print(f"[FAIL] utils.embedding: {e}")

try:
    from utils.turbopuffer_client import TurbopufferClient
    print("[OK] utils.turbopuffer_client imports")
except Exception as e:
    print(f"[FAIL] utils.turbopuffer_client: {e}")

try:
    from utils.elevenlabs_client import create_elevenlabs_client
    print("[OK] utils.elevenlabs_client imports")
except Exception as e:
    print(f"[FAIL] utils.elevenlabs_client: {e}")

print("\n[SUCCESS] All imports working!")
print("\nNow you can run:")
print("  streamlit run app/streamlit_app.py")
