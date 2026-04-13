"""
Turbopuffer Client - Vector database operations for similarity search
Using Turbopuffer v2 API
"""
import os
import logging
from typing import List, Dict, Any, Optional
import time

logger = logging.getLogger(__name__)


class TurbopufferClient:
    """Client for Turbopuffer vector database operations"""
    
    def __init__(self, api_key: Optional[str] = None, namespace: str = "sounds"):
        """
        Initialize Turbopuffer client
        
        Args:
            api_key: Turbopuffer API key (from environment if not provided)
            namespace: Namespace for the vector index
        """
        self.api_key = api_key or os.getenv("TURBOPUFFER_API_KEY")
        if not self.api_key:
            raise ValueError("TURBOPUFFER_API_KEY not found. Please set it in .env or pass as parameter")
        
        self.namespace = namespace
        self.base_url = "https://api.turbopuffer.com/v2"
        self._client = None
        
    def _get_client(self):
        """Get or create httpx client"""
        if self._client is None:
            try:
                import httpx
                self._client = httpx.Client(
                    base_url=self.base_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    },
                    timeout=60.0
                )
            except ImportError:
                raise ImportError("httpx package not installed. Run: pip install httpx")
        return self._client
    
    def _get_async_client(self):
        """Get or create async httpx client"""
        try:
            import httpx
            return httpx.AsyncClient(
                base_url=self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                timeout=60.0
            )
        except ImportError:
            raise ImportError("httpx package not installed. Run: pip install httpx")
    
    def upsert_vectors(
        self,
        vectors: List[List[float]],
        ids: List[Any],
        metadata: Optional[List[Dict[str, Any]]] = None,
        distance_metric: str = "cosine_distance"
    ) -> Dict[str, Any]:
        """
        Insert or update vectors in the namespace
        
        Args:
            vectors: List of embedding vectors
            ids: List of vector IDs
            metadata: Optional list of metadata dictionaries
            distance_metric: Distance metric for ANN index
            
        Returns:
            API response
        """
        client = self._get_client()
        
        # Build upsert rows
        upsert_rows = []
        for vector_id, vector in zip(ids, vectors):
            row = {
                "id": str(vector_id),
                "vector": vector
            }
            if metadata:
                idx = ids.index(vector_id)
                row.update(metadata[idx])
            upsert_rows.append(row)
        
        payload = {
            "upsert_rows": upsert_rows
        }
        
        try:
            logger.info(f"🔄 Upserting {len(vectors)} vectors to namespace '{self.namespace}'")
            response = client.post(
                f"/namespaces/{self.namespace}",
                json=payload
            )
            response.raise_for_status()
            result = response.json()
            logger.info(f"✅ Successfully upserted {len(vectors)} vectors")
            return result
        except Exception as e:
            logger.error(f"❌ Error upserting vectors: {e}")
            if response.text:
                logger.error(f"Response: {response.text}")
            raise
    
    async def upsert_vectors_async(
        self,
        vectors: List[List[float]],
        ids: List[Any],
        metadata: Optional[List[Dict[str, Any]]] = None,
        distance_metric: str = "cosine_distance"
    ) -> Dict[str, Any]:
        """
        Asynchronously insert or update vectors
        
        Args:
            vectors: List of embedding vectors
            ids: List of vector IDs
            metadata: Optional list of metadata dictionaries
            distance_metric: Distance metric for ANN index
            
        Returns:
            API response
        """
        async with self._get_async_client() as client:
            upsert_rows = []
            for vector_id, vector in zip(ids, vectors):
                row = {
                    "id": str(vector_id),
                    "vector": vector
                }
                if metadata:
                    idx = ids.index(vector_id)
                    row.update(metadata[idx])
                upsert_rows.append(row)
            
            payload = {
                "upsert_rows": upsert_rows,
                "distance_metric": distance_metric
            }
            
            try:
                logger.info(f"🔄 Async upserting {len(vectors)} vectors to namespace '{self.namespace}'")
                response = await client.post(
                    f"/namespaces/{self.namespace}",
                    json=payload
                )
                response.raise_for_status()
                result = response.json()
                logger.info(f"✅ Successfully upserted {len(vectors)} vectors")
                return result
            except Exception as e:
                logger.error(f"❌ Error async upserting vectors: {e}")
                raise
    
    def search(
        self,
        vector: List[float],
        top_k: int = 5,
        include_attributes: bool = True,
        vector_column_name: str = "vector"
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors
        
        Args:
            vector: Query vector
            top_k: Number of results to return
            include_attributes: Include metadata in results
            vector_column_name: Name of the vector column
            
        Returns:
            List of search results with scores and metadata
        """
        client = self._get_client()
        
        payload = {
            "queries": [{
                "rank_by": [vector_column_name, "ANN", vector],
                "top_k": top_k,
                "include_attributes": include_attributes
            }]
        }
        
        try:
            logger.info(f"🔍 Searching for top {top_k} similar vectors")
            response = client.post(
                f"/namespaces/{self.namespace}/query",
                json=payload
            )
            response.raise_for_status()
            result = response.json()
            
            # Extract results from the first query
            rows = result.get("rows", [])
            logger.info(f"✅ Found {len(rows)} similar vectors")
            return rows
        except Exception as e:
            logger.error(f"❌ Error searching vectors: {e}")
            if response.text:
                logger.error(f"Response: {response.text}")
            raise
    
    async def search_async(
        self,
        vector: List[float],
        top_k: int = 5,
        include_attributes: bool = True,
        vector_column_name: str = "vector"
    ) -> List[Dict[str, Any]]:
        """
        Asynchronously search for similar vectors
        
        Args:
            vector: Query vector
            top_k: Number of results to return
            include_attributes: Include metadata in results
            vector_column_name: Name of the vector column
            
        Returns:
            List of search results with scores and metadata
        """
        async with self._get_async_client() as client:
            payload = {
                "queries": [{
                    "rank_by": [vector_column_name, "ANN", vector],
                    "top_k": top_k,
                    "include_attributes": include_attributes
                }]
            }
            
            try:
                logger.info(f"🔍 Async searching for top {top_k} similar vectors")
                response = await client.post(
                    f"/namespaces/{self.namespace}/query",
                    json=payload
                )
                response.raise_for_status()
                result = response.json()
                
                # Extract results - Turbopuffer v2 returns rows array
                rows = result.get("rows", [])
                
                # If no rows in response, check for other formats
                if not rows and result:
                    logger.warning(f"⚠️ No rows in response, checking other formats")
                    logger.info(f"Response keys: {list(result.keys())}")
                
                logger.info(f"✅ Found {len(rows)} similar vectors")
                return rows if rows else []
            except Exception as e:
                logger.error(f"❌ Error async searching vectors: {e}")
                raise
    
    def get_namespace_info(self) -> Optional[Dict[str, Any]]:
        """Get information about the namespace"""
        client = self._get_client()
        
        try:
            response = client.get(f"/namespaces/{self.namespace}/metadata")
            if response.status_code == 404:
                logger.info(f"Namespace '{self.namespace}' does not exist")
                return None
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"❌ Error getting namespace info: {e}")
            return None
    
    def delete_namespace(self) -> Dict[str, Any]:
        """Delete the namespace"""
        client = self._get_client()
        
        try:
            logger.warning(f"⚠️ Deleting namespace '{self.namespace}'")
            response = client.delete(f"/namespaces/{self.namespace}")
            response.raise_for_status()
            result = response.json()
            logger.info(f"✅ Namespace '{self.namespace}' deleted")
            return result
        except Exception as e:
            logger.error(f"❌ Error deleting namespace: {e}")
            raise


def create_turbopuffer_client(namespace: str = "sounds") -> TurbopufferClient:
    """
    Factory function to create Turbopuffer client
    
    Args:
        namespace: Namespace name
    
    Returns:
        TurbopufferClient instance
    """
    return TurbopufferClient(namespace=namespace)


async def search_similar_sounds(
    query: str,
    embedding_generator,
    top_k: int = 5,
    namespace: str = "sounds"
) -> List[Dict[str, Any]]:
    """
    Search for similar sounds based on a text query
    
    Args:
        query: Text query
        embedding_generator: EmbeddingGenerator instance
        top_k: Number of results
        namespace: Turbopuffer namespace
    
    Returns:
        List of similar sound results
    """
    client = create_turbopuffer_client(namespace=namespace)
    
    logger.info(f"🔍 Searching for: '{query}'")
    
    query_embedding = embedding_generator.generate_embedding(query)
    
    results = await client.search_async(
        vector=query_embedding,
        top_k=top_k
    )
    
    formatted_results = []
    for result in results:
        formatted_results.append({
            "id": result.get("id"),
            "score": 1 - result.get("dist", 0),  # Convert distance to similarity
            "attributes": result.get("attributes", {})
        })
    
    return formatted_results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    logger.info("🧪 Testing Turbopuffer client...")
    
    try:
        client = create_turbopuffer_client(namespace="test")
        info = client.get_namespace_info()
        if info:
            logger.info(f"Namespace info: {info}")
        else:
            logger.info("Namespace does not exist yet")
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
