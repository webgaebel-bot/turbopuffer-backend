"""
Generate Embeddings Script
Load sounds.json, generate embeddings, and save to JSON
"""
import os
import sys
import json
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.embedding import generate_embeddings_for_dataset
from utils.common import load_json_data, save_json_data, load_environment_variables

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main function to generate embeddings for the sounds dataset"""
    
    logger.info("="*60)
    logger.info("🚀 PHASE 1: GENERATING EMBEDDINGS")
    logger.info("="*60)
    
    load_environment_variables()
    
    data_path = Path(__file__).parent.parent / "data" / "sounds.json"
    output_path = Path(__file__).parent.parent / "data" / "sounds_with_embeddings.json"
    
    logger.info(f"📂 Loading data from: {data_path}")
    data = load_json_data(str(data_path))
    
    logger.info(f"📊 Loaded {len(data)} sound items")
    
    PROVIDER = os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
    logger.info(f"🔧 Using embedding provider: {PROVIDER}")
    
    logger.info("🔄 Generating embeddings (this may take a moment)...")
    embeddings_start = __import__('time').time()
    
    data_with_embeddings = generate_embeddings_for_dataset(
        data=data,
        text_field="description",
        provider=PROVIDER
    )
    
    embeddings_time = __import__('time').time() - embeddings_start
    logger.info(f"⏱️ Embedding generation took {embeddings_time:.2f} seconds")
    
    save_json_data(data_with_embeddings, str(output_path))
    
    logger.info("="*60)
    logger.info("✅ EMBEDDING GENERATION COMPLETE")
    logger.info("="*60)
    
    sample = data_with_embeddings[0]
    logger.info(f"📝 Sample entry:")
    logger.info(f"   Description: {sample['description']}")
    logger.info(f"   Embedding dimension: {len(sample['embedding'])}")
    logger.info(f"   Embedding preview: {sample['embedding'][:5]}...")
    
    return data_with_embeddings


if __name__ == "__main__":
    main()
