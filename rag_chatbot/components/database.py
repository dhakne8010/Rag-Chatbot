"""Vector Database interface and implementation."""
from abc import ABC, abstractmethod
from typing import List, Dict, Any
import chromadb

class VectorDatabase(ABC):
    """Abstract base class for vector database operations."""
    
    @abstractmethod
    async def add_documents(self, texts: List[str], embeddings: List[List[float]], ids: List[str]) -> bool:
        """Add documents to the database."""
        pass
    
    @abstractmethod
    async def query(self, query_embedding: List[float], n_results: int = 3) -> Dict[str, Any]:
        """Query the database."""
        pass
    
    @abstractmethod
    def count(self) -> int:
        """Get the number of documents in the database."""
        pass

class ChromaVectorDB(VectorDatabase):
    """ChromaDB implementation of the vector database."""
    
    def __init__(self, path: str = "chroma_db"):
        """Initialize ChromaDB client."""
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection("docs")
    
    async def add_documents(self, texts: List[str], embeddings: List[List[float]], ids: List[str]) -> bool:
        """Add documents to ChromaDB."""
        try:
            self.collection.add(
                documents=texts,
                embeddings=embeddings,
                ids=ids
            )
            return True
        except Exception as e:
            print(f"Error adding documents to ChromaDB: {e}")
            return False
    
    async def query(self, query_embedding: List[float], n_results: int = 3) -> Dict[str, Any]:
        """Query ChromaDB."""
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results
            )
            return results
        except Exception as e:
            print(f"Error querying ChromaDB: {e}")
            return {"documents": [[]], "distances": [[]]}
    
    def count(self) -> int:
        """Get the number of documents in ChromaDB."""
        return self.collection.count()
