"""
Example Usage Script
Demonstrates various use cases of the AI Sound Generator
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.search_and_generate import complete_pipeline


async def example_1_basic_search():
    """Basic search example"""
    print("\n" + "="*60)
    print("📝 EXAMPLE 1: Basic Sound Search")
    print("="*60)
    
    result = await complete_pipeline(
        query="thunderstorm and heavy rain",
        top_k=5,
        generate_audio=False
    )
    
    print(f"\n✅ Query: {result['query']}")
    print(f"📊 Found {len(result['search_results'])} similar sounds")
    
    return result


async def example_2_music_generation():
    """Music generation example"""
    print("\n" + "="*60)
    print("🎵 EXAMPLE 2: Music Generation")
    print("="*60)
    
    result = await complete_pipeline(
        query="upbeat jazz music with saxophone",
        top_k=5,
        audio_type="music",
        duration_seconds=15.0,
        generate_audio=True
    )
    
    if result['audio_generated']:
        print(f"\n✅ Generated music saved to: {result['audio_path']}")
    else:
        print(f"\n❌ Generation failed: {result.get('error')}")
    
    return result


async def example_3_sfx_generation():
    """Sound effect generation example"""
    print("\n" + "="*60)
    print("🔊 EXAMPLE 3: Sound Effect Generation")
    print("="*60)
    
    result = await complete_pipeline(
        query="scary horror footsteps in dark hallway",
        top_k=5,
        audio_type="sfx",
        generate_audio=True
    )
    
    if result['audio_generated']:
        print(f"\n✅ Generated sound effect saved to: {result['audio_path']}")
    else:
        print(f"\n❌ Generation failed: {result.get('error')}")
    
    return result


async def example_4_auto_detection():
    """Auto-detect audio type example"""
    print("\n" + "="*60)
    print("🎯 EXAMPLE 4: Auto-Detection")
    print("="*60)
    
    queries = [
        "peaceful ocean waves",
        "epic movie soundtrack with orchestra",
        "rain falling on leaves",
        "electronic dance music beat"
    ]
    
    for query in queries:
        print(f"\n🔍 Query: '{query}'")
        result = await complete_pipeline(
            query=query,
            top_k=3,
            audio_type="auto",
            generate_audio=False
        )
        
        print(f"📊 Found {len(result['search_results'])} results")
        if result['search_results']:
            best = result['search_results'][0]
            print(f"🎯 Best match: {best['description']}")
    
    return True


async def example_5_batch_processing():
    """Batch processing example"""
    print("\n" + "="*60)
    print("📦 EXAMPLE 5: Batch Processing")
    print("="*60)
    
    queries = [
        "scary horror music",
        "happy pop song",
        "nature ambient sounds",
        "action movie effects",
        "calm meditation music"
    ]
    
    results = []
    
    for i, query in enumerate(queries, 1):
        print(f"\n[{i}/{len(queries)}] Processing: {query}")
        
        result = await complete_pipeline(
            query=query,
            top_k=3,
            audio_type="auto",
            generate_audio=False
        )
        
        results.append(result)
        
        print(f"✅ Processed: {query}")
    
    print("\n" + "="*60)
    print("📊 BATCH SUMMARY")
    print("="*60)
    
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['query']}")
        print(f"   Results: {len(result['search_results'])}")
    
    return results


async def main():
    """Run all examples"""
    print("\n" + "🎉" * 30)
    print("AI SOUND GENERATOR - USAGE EXAMPLES")
    print("🎉" * 30)
    
    examples = [
        ("Basic Search", example_1_basic_search),
        ("Music Generation", example_2_music_generation),
        ("Sound Effect Generation", example_3_sfx_generation),
        ("Auto-Detection", example_4_auto_detection),
        ("Batch Processing", example_5_batch_processing)
    ]
    
    for name, func in examples:
        try:
            await func()
            print(f"\n✅ Example '{name}' completed successfully\n")
        except Exception as e:
            print(f"\n❌ Example '{name}' failed: {e}\n")
        
        print("\n" + "-"*60 + "\n")
    
    print("\n" + "="*60)
    print("✨ ALL EXAMPLES COMPLETED")
    print("="*60)


if __name__ == "__main__":
    asyncio.run(main())
