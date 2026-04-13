"""
ElevenLabs Client - Audio generation using ElevenLabs API (Sound Effects & Music)
"""
import os
import logging
import time
from typing import Optional, List, Dict, Any
from pathlib import Path

logger = logging.getLogger(__name__)


class ElevenLabsClient:
    """Client for ElevenLabs API audio generation"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize ElevenLabs client
        
        Args:
            api_key: ElevenLabs API key (from environment if not provided)
        """
        self.api_key = api_key or os.getenv("ELEVENLABS_API_KEY")
        if not self.api_key:
            raise ValueError("ELEVENLABS_API_KEY not found. Please set it in .env or pass as parameter")
        
        self._client = None
    
    def _get_client(self):
        """Get or create ElevenLabs client"""
        if self._client is None:
            try:
                from elevenlabs import ElevenLabs
                self._client = ElevenLabs(api_key=self.api_key)
                logger.info("ElevenLabs client initialized")
            except ImportError:
                raise ImportError("elevenlabs package not installed. Run: pip install elevenlabs")
        return self._client
    
    def generate_sound_effect(
        self,
        prompt: str,
        duration_seconds: Optional[float] = None,
        prompt_influence: float = 0.3,
        output_path: Optional[str] = None
    ) -> str:
        """
        Generate a sound effect
        
        Args:
            prompt: Text description of the sound
            duration_seconds: Desired duration (optional)
            prompt_influence: How much the prompt influences generation (0-1)
            output_path: Output file path
            
        Returns:
            Path to the generated audio file
        """
        client = self._get_client()
        
        try:
            logger.info(f"Generating sound effect: '{prompt}'")
            
            # Use text_to_sound_effects API
            params = {
                "text": prompt,
                "prompt_influence": prompt_influence
            }
            
            if duration_seconds:
                params["duration_seconds"] = duration_seconds
            
            # Generate audio
            audio_generator = client.text_to_sound_effects.convert(**params)
            audio_data = b"".join(audio_generator)
            
            if output_path is None:
                output_dir = Path(__file__).parent.parent / "outputs"
                output_dir.mkdir(exist_ok=True)
                output_path = str(output_dir / f"sound_effect_{int(time.time())}.mp3")
            
            with open(output_path, "wb") as f:
                f.write(audio_data)
            
            logger.info(f"Sound effect saved to: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error generating sound effect: {e}")
            raise
    
    def generate_music(
        self,
        prompt: str,
        duration_seconds: float = 30.0,
        output_path: Optional[str] = None
    ) -> str:
        """
        Generate music
        
        Args:
            prompt: Text description of the music
            duration_seconds: Desired duration (default: 30 seconds)
            output_path: Output file path
            
        Returns:
            Path to the generated audio file
        """
        client = self._get_client()
        
        try:
            logger.info(f"Generating music: '{prompt}'")
            
            # Use text_to_music API if available
            try:
                audio_generator = client.text_to_music.convert(
                    text=prompt,
                    duration_seconds=duration_seconds
                )
            except AttributeError:
                # Fallback to sound effects if music API not available
                logger.warning("Music API not available, using sound effects instead")
                return self.generate_sound_effect(
                    prompt=f"music: {prompt}",
                    duration_seconds=duration_seconds,
                    output_path=output_path
                )
            
            audio_data = b"".join(audio_generator)
            
            if output_path is None:
                output_dir = Path(__file__).parent.parent / "outputs"
                output_dir.mkdir(exist_ok=True)
                output_path = str(output_dir / f"music_{int(time.time())}.mp3")
            
            with open(output_path, "wb") as f:
                f.write(audio_data)
            
            logger.info(f"Music saved to: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error generating music: {e}")
            raise


def create_elevenlabs_client() -> ElevenLabsClient:
    """
    Factory function to create ElevenLabs client
    
    Returns:
        ElevenLabsClient instance
    """
    return ElevenLabsClient()


def optimize_prompt_from_results(
    query: str,
    search_results: List[Dict[str, Any]],
    audio_type: str = "auto"
) -> str:
    """
    Optimize generation prompt from search results
    
    Args:
        query: Original user query
        search_results: List of similar sound matches
        audio_type: Audio type (sfx, music, auto)
    
    Returns:
        Optimized prompt for ElevenLabs
    """
    if not search_results:
        return query
    
    descriptions = [r.get("description", "") for r in search_results if r.get("description")]
    tags = []
    for r in search_results:
        tags.extend(r.get("tags", []))
    
    combined_desc = " ".join(descriptions)
    top_tags = list(set(tags))[:5]
    
    tag_str = ", ".join(top_tags) if top_tags else ""
    
    if audio_type == "music":
        optimized = f"Create music: {query}"
        if combined_desc:
            optimized += f". Style reference: {combined_desc[:150]}"
        if tag_str:
            optimized += f". Keywords: {tag_str}"
    else:
        optimized = f"Create sound effect: {query}"
        if combined_desc:
            optimized += f". Reference sounds: {combined_desc[:150]}"
        if tag_str:
            optimized += f". Keywords: {tag_str}"
    
    logger.info(f"Optimized prompt: {optimized[:100]}...")
    return optimized


if __name__ == "__main__":
    import time
    logging.basicConfig(level=logging.INFO)
    
    logger.info("Testing ElevenLabs client...")
    
    try:
        client = create_elevenlabs_client()
        logger.info("ElevenLabs client created successfully")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
