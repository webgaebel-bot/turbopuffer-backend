"""
Common utilities for the AI Sound Generator system
"""
import os
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_environment_variables():
    """Load environment variables from .env file"""
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip().strip('"')


def load_json_data(filepath: str):
    """Load JSON data from a file"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"✅ Loaded {len(data)} items from {filepath}")
        return data
    except Exception as e:
        logger.error(f"❌ Error loading JSON file: {e}")
        raise


def save_json_data(data, filepath: str):
    """Save data to a JSON file"""
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"✅ Saved data to {filepath}")
    except Exception as e:
        logger.error(f"❌ Error saving JSON file: {e}")
        raise


def ensure_directory(directory: str):
    """Ensure a directory exists"""
    os.makedirs(directory, exist_ok=True)


def get_project_root():
    """Get the project root directory"""
    return Path(__file__).parent.parent
