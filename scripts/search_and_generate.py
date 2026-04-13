"""
Search and Generate Script
Complete pipeline: Text -> Embedding -> Search -> Generate Audio
"""
import os
import sys
import json
import logging
from pathlib import Path
import asyncio

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.embedding import create_embedding_generator
from utils.turbopuffer_client import TurbopufferClient
from utils.elevenlabs_client import create_elevenlabs_client, optimize_prompt_from_results
from utils.common import load_environment_variables

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


async def search_similar_sounds(
    query: str,
    top_k: int = 5,
    namespace: str = "sounds"
):
    """
    Search for similar sounds using vector similarity
    
    Args:
        query: User query text
        top_k: Number of results to return
        namespace: Turbopuffer namespace
        
    Returns:
        List of similar sound results
    """
    logger.info("="*60)
    logger.info("🔍 PHASE 3: SEARCHING SIMILAR SOUNDS")
    logger.info("="*60)
    
    load_environment_variables()
    
    provider = os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
    embedding_generator = create_embedding_generator(provider=provider)
    
    client = TurbopufferClient(namespace=namespace)
    
    logger.info(f"🔍 Searching for: '{query}'")
    
    logger.info("🔄 Converting query to embedding...")
    query_embedding = embedding_generator.generate_embedding(query)
    logger.info(f"✅ Query embedding generated (dimension: {len(query_embedding)})")
    
    logger.info("🔄 Searching vector database...")
    search_results = await client.search_async(
        vector=query_embedding,
        top_k=top_k
    )
    
    logger.info("="*60)
    logger.info("📊 SEARCH RESULTS")
    logger.info("="*60)
    
    formatted_results = []
    for i, result in enumerate(search_results, 1):
        formatted = {
            "rank": i,
            "id": result.get("id"),
            "score": result.get("score", 0),
            "description": result.get("attributes", {}).get("description", ""),
            "tags": result.get("attributes", {}).get("tags", [])
        }
        formatted_results.append(formatted)
        
        logger.info(f"\n{i}. {formatted['description']}")
        logger.info(f"   📊 Similarity Score: {formatted['score']:.4f}")
        logger.info(f"   🏷️  Tags: {', '.join(formatted['tags'])}")
    
    return formatted_results


def generate_audio_from_prompt(
    prompt: str,
    audio_type: str = "auto",
    duration_seconds: float = 30.0
):
    """
    Generate audio from a text prompt
    
    Args:
        prompt: Text prompt for audio generation
        audio_type: 'sfx', 'music', or 'auto'
        duration_seconds: Duration for music generation
        
    Returns:
        Path to generated audio file
    """
    logger.info("="*60)
    logger.info("🎵 PHASE 4: GENERATING AUDIO")
    logger.info("="*60)
    
    load_environment_variables()
    
    client = create_elevenlabs_client()
    
    detected_type = client._detect_audio_type(prompt)
    if audio_type == "auto":
        audio_type = detected_type
    
    logger.info(f"🎯 Detected audio type: {audio_type}")
    logger.info(f"📝 Using prompt: {prompt}")
    
    try:
        if audio_type == "music":
            logger.info("🔄 Generating music (this may take a minute)...")
            output_path = client.generate_music(
                prompt=prompt,
                duration_seconds=duration_seconds
            )
        else:
            logger.info("🔄 Generating sound effect (this may take a minute)...")
            output_path = client.generate_sound_effect(
                prompt=prompt
            )
        
        logger.info("="*60)
        logger.info("✅ AUDIO GENERATION COMPLETE")
        logger.info("="*60)
        logger.info(f"📁 Output file: {output_path}")
        
        return output_path
        
    except Exception as e:
        logger.error(f"❌ Audio generation failed: {e}")
        raise


async def complete_pipeline(
    query: str,
    top_k: int = 5,
    audio_type: str = "auto",
    duration_seconds: float = 30.0,
    namespace: str = "sounds",
    generate_audio: bool = True
):
    """
    Complete search and generate pipeline
    
    Args:
        query: User query
        top_k: Number of search results
        audio_type: Audio type to generate
        duration_seconds: Duration for music
        namespace: Turbopuffer namespace
        generate_audio: Whether to generate audio
        
    Returns:
        Dictionary with all results
    """
    logger.info("\n" + "="*60)
    logger.info("🚀 COMPLETE SEARCH & GENERATE PIPELINE")
    logger.info("="*60)
    logger.info(f"📝 User Query: {query}")
    logger.info(f"🎯 Audio Type: {audio_type}")
    logger.info(f"🔢 Top K Results: {top_k}")
    logger.info("="*60 + "\n")
    
    search_results = await search_similar_sounds(
        query=query,
        top_k=top_k,
        namespace=namespace
    )
    
    optimized_prompt = optimize_prompt_from_results(
        query=query,
        search_results=search_results,
        audio_type=audio_type
    )
    
    result = {
        "query": query,
        "audio_type": audio_type,
        "search_results": search_results,
        "optimized_prompt": optimized_prompt,
        "audio_generated": False,
        "audio_path": None
    }
    
    if generate_audio:
        try:
            audio_path = generate_audio_from_prompt(
                prompt=optimized_prompt,
                audio_type=audio_type,
                duration_seconds=duration_seconds
            )
            result["audio_generated"] = True
            result["audio_path"] = audio_path
        except Exception as e:
            result["error"] = str(e)
            logger.error(f"❌ Pipeline error: {e}")
    
    return result


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Search and generate audio")
    parser.add_argument("--query", type=str, required=True, help="Search query")
    parser.add_argument("--top-k", type=int, default=5, help="Number of search results")
    parser.add_argument("--audio-type", type=str, default="auto", choices=["auto", "sfx", "music"], help="Audio type")
    parser.add_argument("--duration", type=float, default=30.0, help="Music duration in seconds")
    parser.add_argument("--namespace", type=str, default="sounds", help="Turbopuffer namespace")
    parser.add_argument("--no-generate", action="store_true", help="Skip audio generation")
    
    args = parser.parse_args()
    
    result = asyncio.run(
        complete_pipeline(
            query=args.query,
            top_k=args.top_k,
            audio_type=args.audio_type,
            duration_seconds=args.duration,
            namespace=args.namespace,
            generate_audio=not args.no_generate
        )
    )
    
    print("\n" + "="*60)
    print("📋 FINAL RESULT")
    print("="*60)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
