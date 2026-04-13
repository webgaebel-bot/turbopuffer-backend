"""
Upload to Turbopuffer Script
Load embeddings and upload to Turbopuffer vector database
"""
import os
import sys
import json
import logging
from pathlib import Path
import asyncio

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.turbopuffer_client import TurbopufferClient
from utils.embedding import create_embedding_generator
from utils.common import load_json_data, load_environment_variables

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def upload_to_turbopuffer(
    data_path: str = None,
    namespace: str = "sounds",
    recreate: bool = False
):
    """
    Upload embeddings to Turbopuffer
    
    Args:
        data_path: Path to JSON file with embeddings
        namespace: Turbopuffer namespace name
        recreate: Whether to delete and recreate the namespace
    """
    if data_path is None:
        data_path = Path(__file__).parent.parent / "data" / "sounds_with_embeddings.json"
    else:
        data_path = Path(data_path)
    
    logger.info("="*60)
    logger.info("🚀 PHASE 2: UPLOADING TO TURBOPUFFER")
    logger.info("="*60)
    
    load_environment_variables()
    
    logger.info(f"📂 Loading embeddings from: {data_path}")
    data = load_json_data(str(data_path))
    
    logger.info(f"📊 Loaded {len(data)} items with embeddings")
    
    client = TurbopufferClient(namespace=namespace)
    
    if recreate:
        logger.warning("⚠️ Recreating namespace (deleting existing)...")
        try:
            client.delete_namespace()
        except Exception as e:
            logger.info(f"Namespace didn't exist or couldn't be deleted: {e}")
    
    generator = create_embedding_generator(
        provider=os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
    )
    dimension = generator.get_embedding_dimension()
    
    logger.info(f"📐 Embedding dimension: {dimension}")
    
    try:
        client.create_namespace(
            dimension=dimension,
            distance="cosine",
            vector_column_name="embedding"
        )
    except Exception as e:
        logger.warning(f"Could not create namespace (may already exist): {e}")
    
    vectors = []
    ids = []
    metadata = []
    
    for item in data:
        vectors.append(item["embedding"])
        ids.append(str(item["id"]))
        metadata.append({
            "description": item.get("description", ""),
            "tags": item.get("tags", []),
            "id": item.get("id")
        })
    
    logger.info(f"📦 Prepared {len(vectors)} vectors for upload")
    
    try:
        result = asyncio.run(
            client.upsert_vectors_async(
                vectors=vectors,
                ids=ids,
                metadata=metadata
            )
        )
        
        logger.info("="*60)
        logger.info("✅ TURBOPUFFER UPLOAD COMPLETE")
        logger.info("="*60)
        
        logger.info(f"📝 Upload result: {json.dumps(result, indent=2)}")
        
    except Exception as e:
        logger.error(f"❌ Error uploading to Turbopuffer: {e}")
        raise


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Upload embeddings to Turbopuffer")
    parser.add_argument("--data", type=str, help="Path to JSON file with embeddings")
    parser.add_argument("--namespace", type=str, default="sounds", help="Namespace name")
    parser.add_argument("--recreate", action="store_true", help="Delete and recreate namespace")
    
    args = parser.parse_args()
    
    upload_to_turbopuffer(
        data_path=args.data,
        namespace=args.namespace,
        recreate=args.recreate
    )


if __name__ == "__main__":
    main()
