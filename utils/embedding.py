"""
Embedding Module - Generate text embeddings using OpenAI or Sentence-Transformers
"""
import os
import logging
from typing import List, Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generate embeddings for text using OpenAI or Sentence-Transformers"""
    
    def __init__(self, provider: str = "openai", model: Optional[str] = None):
        """
        Initialize embedding generator
        
        Args:
            provider: 'openai' or 'sentence-transformers'
            model: Model name (optional, uses defaults if not specified)
        """
        self.provider = provider.lower()
        self.model = model
        self._client = None
        self._model = None
        
    def _get_openai_client(self):
        """Get or create OpenAI client"""
        if self._client is None:
            try:
                from openai import OpenAI
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY not found in environment")
                self._client = OpenAI(api_key=api_key)
            except ImportError:
                raise ImportError("openai package not installed. Run: pip install openai")
        return self._client
    
    def _get_sentence_model(self):
        """Get or create Sentence-Transformers model"""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                model_name = self.model or "all-MiniLM-L6-v2"
                logger.info(f"🔄 Loading Sentence-Transformer model: {model_name}")
                self._model = SentenceTransformer(model_name)
                logger.info("✅ Sentence-Transformer model loaded")
            except ImportError:
                raise ImportError("sentence-transformers package not installed. Run: pip install sentence-transformers")
        return self._model
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text
        
        Args:
            text: Input text to embed
            
        Returns:
            List of floats representing the embedding vector
        """
        if self.provider == "openai":
            return self._generate_openai_embedding(text)
        elif self.provider == "sentence-transformers":
            return self._generate_sentence_embedding(text)
        else:
            raise ValueError(f"Unknown provider: {self.provider}. Use 'openai' or 'sentence-transformers'")
    
    def _generate_openai_embedding(self, text: str) -> List[float]:
        """Generate embedding using OpenAI API"""
        client = self._get_openai_client()
        model = self.model or "text-embedding-3-small"
        
        try:
            logger.info(f"🔄 Generating OpenAI embedding with model: {model}")
            response = client.embeddings.create(
                model=model,
                input=text
            )
            embedding = response.data[0].embedding
            logger.info("✅ OpenAI embedding generated")
            return embedding
        except Exception as e:
            logger.error(f"❌ Error generating OpenAI embedding: {e}")
            raise
    
    def _generate_sentence_embedding(self, text: str) -> List[float]:
        """Generate embedding using Sentence-Transformers"""
        model = self._get_sentence_model()
        
        try:
            embedding = model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"❌ Error generating sentence embedding: {e}")
            raise
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts
        
        Args:
            texts: List of input texts to embed
            
        Returns:
            List of embedding vectors
        """
        if self.provider == "openai":
            return self._generate_openai_embeddings_batch(texts)
        elif self.provider == "sentence-transformers":
            return self._generate_sentence_embeddings_batch(texts)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")
    
    def _generate_openai_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using OpenAI API in batch"""
        client = self._get_openai_client()
        model = self.model or "text-embedding-3-small"
        
        try:
            logger.info(f"🔄 Generating {len(texts)} OpenAI embeddings in batch")
            response = client.embeddings.create(
                model=model,
                input=texts
            )
            embeddings = [item.embedding for item in response.data]
            logger.info(f"✅ Generated {len(embeddings)} embeddings")
            return embeddings
        except Exception as e:
            logger.error(f"❌ Error generating batch embeddings: {e}")
            raise
    
    def _generate_sentence_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using Sentence-Transformers in batch"""
        model = self._get_sentence_model()
        
        try:
            logger.info(f"🔄 Generating {len(texts)} sentence embeddings in batch")
            embeddings = model.encode(texts, convert_to_numpy=True)
            embeddings_list = embeddings.tolist()
            logger.info(f"✅ Generated {len(embeddings_list)} embeddings")
            return embeddings_list
        except Exception as e:
            logger.error(f"❌ Error generating batch embeddings: {e}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings for the current model"""
        if self.provider == "openai":
            model = self.model or "text-embedding-3-small"
            if "3-small" in model:
                return 1536
            elif "3-large" in model:
                return 3072
            elif "ada" in model:
                return 1536
            return 1536
        elif self.provider == "sentence-transformers":
            model = self.model or "all-MiniLM-L6-v2"
            if "MiniLM" in model:
                return 384
            return 384
        return 1536


def create_embedding_generator(provider: str = "openai", model: Optional[str] = None) -> EmbeddingGenerator:
    """
    Factory function to create an embedding generator
    
    Args:
        provider: 'openai' or 'sentence-transformers'
        model: Optional model name
        
    Returns:
        EmbeddingGenerator instance
    """
    return EmbeddingGenerator(provider=provider, model=model)


def generate_embeddings_for_dataset(
    data: List[Dict[str, Any]], 
    text_field: str = "description",
    provider: str = "openai",
    model: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Generate embeddings for a dataset
    
    Args:
        data: List of dictionaries containing text data
        text_field: Field name containing the text to embed
        provider: Embedding provider
        model: Optional model name
        
    Returns:
        List of dictionaries with embeddings added
    """
    generator = create_embedding_generator(provider=provider, model=model)
    
    texts = [item[text_field] for item in data]
    embeddings = generator.generate_embeddings_batch(texts)
    
    result = []
    for item, embedding in zip(data, embeddings):
        item_copy = item.copy()
        item_copy["embedding"] = embedding
        result.append(item_copy)
    
    logger.info(f"✅ Generated embeddings for {len(result)} items")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    logger.info("🧪 Testing embedding generator...")
    
    generator = create_embedding_generator(provider="sentence-transformers")
    
    test_texts = [
        "A loud thunderstorm with heavy rain",
        "Calm peaceful ocean waves",
        "Dark mysterious music"
    ]
    
    embeddings = generator.generate_embeddings_batch(test_texts)
    
    for text, emb in zip(test_texts, embeddings):
        logger.info(f"Text: {text}")
        logger.info(f"Embedding dimension: {len(emb)}")
        logger.info(f"First 5 values: {emb[:5]}")
        logger.info("---")
