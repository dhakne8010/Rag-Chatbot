"""Retriever component for fetching relevant context."""
from abc import ABC, abstractmethod
from typing import List
from sentence_transformers import SentenceTransformer
from .database import VectorDatabase

class Retriever(ABC):
    """Abstract base class for retrieval operations."""
    
    @abstractmethod
    async def get_relevant_context(self, query: str, n_results: int = 3) -> str:
        """Retrieve relevant context for a query."""
        pass

class EmbeddingRetriever(Retriever):
    """Implementation of retriever using sentence transformers."""
    
    def __init__(self, db: VectorDatabase, model_name: str = "all-mpnet-base-v2"):
        """Initialize the retriever with a database and embedding model."""
        self.db = db
        self.model = SentenceTransformer(model_name)
    
    async def get_relevant_context(self, query: str, n_results: int = 3) -> str:
        """Get relevant context using embeddings."""
        try:
            # Generate query embedding
            query_embedding = self.model.encode([query])[0]
            
            # Query the database
            results = await self.db.query(query_embedding.tolist(), n_results)
            
            # Return concatenated documents
            if results["documents"] and results["documents"][0]:
                return "\n\n".join(results["documents"][0])
            else:
                return "No relevant context found."
                
        except Exception as e:
            print(f"Error retrieving context: {e}")
            return "Error retrieving context."
    
    def encode_documents(self, texts: List[str]) -> List[List[float]]:
        """Encode documents into embeddings."""
        return self.model.encode(texts).tolist()
