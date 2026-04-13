"""
Configuration Settings
Centralized configuration for the AI Sound Generator system
"""
import os
from pathlib import Path
from typing import Dict, Any

PROJECT_ROOT = Path(__file__).parent.parent

CONFIG: Dict[str, Any] = {
    "project": {
        "name": "AI Sound & Music Generator",
        "version": "1.0.0",
        "root": PROJECT_ROOT
    },
    
    "data": {
        "sounds_file": PROJECT_ROOT / "data" / "sounds.json",
        "embeddings_file": PROJECT_ROOT / "data" / "sounds_with_embeddings.json",
        "output_dir": PROJECT_ROOT / "outputs"
    },
    
    "embedding": {
        "provider": os.getenv("EMBEDDING_PROVIDER", "sentence-transformers"),
        "model": {
            "openai": os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            "sentence-transformers": "all-MiniLM-L6-v2"
        },
        "dimension": {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "all-MiniLM-L6-v2": 384
        }
    },
    
    "turbopuffer": {
        "namespace": os.getenv("TURBOPUFFER_NAMESPACE", "sounds"),
        "vector_column": "embedding",
        "distance": "cosine"
    },
    
    "elevenlabs": {
        "default_duration": 30.0,
        "prompt_influence": 0.3
    },
    
    "search": {
        "default_top_k": 5,
        "max_top_k": 10
    },
    
    "logging": {
        "level": os.getenv("LOG_LEVEL", "INFO"),
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    }
}


def get_config(key: str, default: Any = None) -> Any:
    """
    Get a configuration value
    
    Args:
        key: Configuration key (supports dot notation)
        default: Default value if key not found
        
    Returns:
        Configuration value
    """
    keys = key.split(".")
    value = CONFIG
    
    for k in keys:
        if isinstance(value, dict) and k in value:
            value = value[k]
        else:
            return default
    
    return value


def get_embedding_dimension() -> int:
    """Get embedding dimension based on current provider"""
    provider = get_config("embedding.provider")
    model_key = get_config(f"embedding.model.{provider}", "all-MiniLM-L6-v2")
    
    return get_config(f"embedding.dimension.{model_key}", 384)


def ensure_directories():
    """Ensure all required directories exist"""
    dirs = [
        get_config("data.output_dir"),
        get_config("project.root") / "data",
        get_config("project.root") / "outputs"
    ]
    
    for directory in dirs:
        Path(directory).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    print("🔧 Current Configuration:")
    print(f"Provider: {get_config('embedding.provider')}")
    print(f"Namespace: {get_config('turbopuffer.namespace')}")
    print(f"Dimension: {get_embedding_dimension()}")
    print(f"Top K: {get_config('search.default_top_k')}")
