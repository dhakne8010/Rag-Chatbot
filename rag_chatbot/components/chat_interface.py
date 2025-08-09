"""FastAPI interface for the chatbot."""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from contextlib import asynccontextmanager
import uvicorn

from .database import VectorDatabase, ChromaVectorDB
from .retriever import Retriever, EmbeddingRetriever
from .generator import Generator, GroqGenerator

class Question(BaseModel):
    question: str

class Answer(BaseModel):
    answer: str

class DocumentIngestion(BaseModel):
    texts: List[str]

class ChatInterface:
    """FastAPI interface for the RAG chatbot."""
    
    def __init__(self, db: VectorDatabase, retriever: Retriever, generator: Generator):
        """Initialize the chat interface with its components."""
        self.db = db
        self.retriever = retriever
        self.generator = generator
        self.app = self._create_app()
    
    def _create_app(self) -> FastAPI:
        """Create and configure the FastAPI application."""
        app = FastAPI(title="RAG Chatbot")
        
        # Add CORS middleware
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # Register routes
        self._register_routes(app)
        
        return app
    
    def _register_routes(self, app: FastAPI):
        """Register API routes."""
        
        @app.post("/ask", response_model=Answer)
        async def ask_question(question: Question):
            """Ask a question and get an answer using RAG."""
            if not question.question.strip():
                raise HTTPException(status_code=400, detail="Question cannot be empty")
            
            try:
                # Get context
                context = await self.retriever.get_relevant_context(question.question)
                # Generate answer
                answer = await self.generator.generate_response(question.question, context)
                return Answer(answer=answer)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")
        
        @app.post("/ingest")
        async def ingest_docs(document_data: DocumentIngestion):
            """Ingest documents into the vector database."""
            if not document_data.texts:
                raise HTTPException(status_code=400, detail="No documents provided")
            
            # Filter out empty texts
            valid_texts = [text.strip() for text in document_data.texts if text.strip()]
            
            if not valid_texts:
                raise HTTPException(status_code=400, detail="No valid documents provided")
            
            try:
                # Generate embeddings
                embeddings = self.retriever.encode_documents(valid_texts)
                # Add to database
                success = await self.db.add_documents(
                    texts=valid_texts,
                    embeddings=embeddings,
                    ids=[f"doc_{i}_{hash(text)}" for i, text in enumerate(valid_texts)]
                )
                
                if success:
                    return {"status": "success", "message": f"Ingested {len(valid_texts)} documents"}
                else:
                    raise HTTPException(status_code=500, detail="Failed to ingest documents")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Error ingesting documents: {str(e)}")
        
        @app.get("/")
        async def root():
            """Health check endpoint."""
            return {"message": "RAG Chatbot API is running", "status": "healthy"}
        
        @app.get("/stats")
        async def get_stats():
            """Get database statistics."""
            try:
                count = self.db.count()
                return {"document_count": count}
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Error getting stats: {str(e)}")
    
    def run(self, host: str = "0.0.0.0", port: int = 8000):
        """Run the FastAPI application."""
        uvicorn.run(self.app, host=host, port=port, reload=True)
