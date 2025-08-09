"""Tests for the retriever component."""
import pytest
from rag_chatbot.components.retriever import EmbeddingRetriever
from rag_chatbot.components.database import ChromaVectorDB

@pytest.fixture
def db():
    """Create a test database."""
    return ChromaVectorDB(path="test_chroma_db")

@pytest.fixture
def retriever(db):
    """Create a test retriever."""
    return EmbeddingRetriever(db)

@pytest.mark.asyncio
async def test_get_relevant_context(retriever):
    """Test retrieving context."""
    # Add test documents
    texts = ["This is a test document.", "This is another test document."]
    embeddings = retriever.encode_documents(texts)
    await retriever.db.add_documents(
        texts=texts,
        embeddings=embeddings,
        ids=["test1", "test2"]
    )
    
    # Test retrieval
    context = await retriever.get_relevant_context("test document")
    assert context is not None
    assert isinstance(context, str)
    assert "test document" in context.lower()
