"""
Test Script - Verify all components are working correctly
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.common import load_environment_variables, load_json_data

load_environment_variables()


def test_imports():
    """Test that all modules can be imported"""
    print("="*60)
    print("🧪 Testing Module Imports")
    print("="*60)
    
    modules = [
        ("embedding", "EmbeddingGenerator"),
        ("turbopuffer_client", "TurbopufferClient"),
        ("elevenlabs_client", "ElevenLabsClient"),
    ]
    
    all_passed = True
    
    for module_name, class_name in modules:
        try:
            module = __import__(f"utils.{module_name}", fromlist=[class_name])
            cls = getattr(module, class_name)
            print(f"✅ {module_name}.{class_name}")
        except Exception as e:
            print(f"❌ {module_name}.{class_name}: {e}")
            all_passed = False
    
    return all_passed


def test_environment():
    """Test that environment variables are set"""
    print("\n" + "="*60)
    print("🔐 Testing Environment Variables")
    print("="*60)
    
    required_vars = [
        "OPENAI_API_KEY",
        "TURBOPUFFER_API_KEY",
        "ELEVENLABS_API_KEY"
    ]
    
    optional_vars = [
        "EMBEDDING_PROVIDER",
        "TURBOPUFFER_NAMESPACE"
    ]
    
    all_required = True
    
    for var in required_vars:
        value = os.getenv(var)
        if value and value != f"your-{var.lower()}-key-here":
            print(f"✅ {var}: Set")
        else:
            print(f"⚠️  {var}: Not set (optional for testing)")
    
    for var in optional_vars:
        value = os.getenv(var)
        if value:
            print(f"✅ {var}: {value}")
        else:
            print(f"⚠️  {var}: Not set (will use default)")
    
    return True


def test_data_files():
    """Test that data files exist and are valid"""
    print("\n" + "="*60)
    print("📁 Testing Data Files")
    print("="*60)
    
    project_root = Path(__file__).parent.parent
    
    data_files = [
        "data/sounds.json",
        "data/sounds_with_embeddings.json"
    ]
    
    all_exist = True
    
    for data_file in data_files:
        filepath = project_root / data_file
        if filepath.exists():
            print(f"✅ {data_file} exists")
            
            if data_file.endswith(".json"):
                try:
                    data = load_json_data(str(filepath))
                    print(f"   📊 Contains {len(data)} items")
                except Exception as e:
                    print(f"   ❌ Error loading: {e}")
                    all_exist = False
        else:
            print(f"⚠️  {data_file} does not exist (will be created by scripts)")
    
    return all_exist


def test_directories():
    """Test that required directories exist"""
    print("\n" + "="*60)
    print("📂 Testing Directory Structure")
    print("="*60)
    
    project_root = Path(__file__).parent.parent
    
    required_dirs = [
        "data",
        "scripts",
        "app",
        "utils",
        "outputs"
    ]
    
    all_exist = True
    
    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists() and dir_path.is_dir():
            print(f"✅ {dir_name}/")
        else:
            print(f"❌ {dir_name}/ missing")
            all_exist = False
    
    return all_exist


def test_api_keys_configured():
    """Check if API keys are properly configured"""
    print("\n" + "="*60)
    print("🔑 API Key Configuration Status")
    print("="*60)
    
    keys = {
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "TURBOPUFFER_API_KEY": os.getenv("TURBOPUFFER_API_KEY"),
        "ELEVENLABS_API_KEY": os.getenv("ELEVENLABS_API_KEY")
    }
    
    configured = 0
    
    for key_name, key_value in keys.items():
        if key_value and key_value != f"your-{key_name.lower()}-key-here":
            print(f"✅ {key_name}: Configured")
            configured += 1
        else:
            print(f"⚠️  {key_name}: Not configured")
    
    print(f"\n📊 {configured}/{len(keys)} API keys configured")
    
    if configured == 0:
        print("\n⚠️  WARNING: No API keys configured. You'll need to set them in .env file.")
        print("   Get your keys from:")
        print("   - OpenAI: https://platform.openai.com/api-keys")
        print("   - Turbopuffer: https://turbopuffer.com/")
        print("   - ElevenLabs: https://elevenlabs.io/api")
    
    return configured > 0


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("🚀 AI SOUND GENERATOR - SYSTEM TEST")
    print("="*60 + "\n")
    
    results = {
        "Imports": test_imports(),
        "Directories": test_directories(),
        "Data Files": test_data_files(),
        "Environment": test_environment(),
        "API Keys": test_api_keys_configured()
    }
    
    print("\n" + "="*60)
    print("📋 TEST SUMMARY")
    print("="*60)
    
    all_passed = True
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "="*60)
    
    if all_passed:
        print("✅ All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Generate embeddings: python scripts/generate_embeddings.py")
        print("2. Upload to Turbopuffer: python scripts/upload_to_turbopuffer.py")
        print("3. Run the app: streamlit run app/streamlit_app.py")
    else:
        print("⚠️  Some tests failed. Please check the configuration.")
    
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
