from typing import List
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from dotenv import load_dotenv
import asyncio
from contextlib import asynccontextmanager

# Load environment variables from .env file
load_dotenv()

# Global variables for models
embedding_model = None
groq_client = None
collection = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize models on startup
    global embedding_model, groq_client, collection
    
    # Initialize ChromaDB
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_or_create_collection("docs")
    
    # Initialize models
    embedding_model = SentenceTransformer("all-mpnet-base-v2")
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY environment variable is required")
    
    yield
    
    # Cleanup (if needed)

# Initialize FastAPI app with lifespan
app = FastAPI(title="RAG Chatbot", lifespan=lifespan)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

class Question(BaseModel):
    question: str

class Answer(BaseModel):
    answer: str

class DocumentIngestion(BaseModel):
    texts: List[str]

# Document ingestion
async def ingest_documents(texts: List[str]):
    """Ingest documents into the vector database"""
    try:
        # Generate embeddings
        embeddings = embedding_model.encode(texts)
        
        # Add to ChromaDB
        collection.add(
            documents=texts,
            embeddings=embeddings.tolist(),
            ids=[f"doc_{i}_{hash(text)}" for i, text in enumerate(texts)]  # Better ID generation
        )
        return True
    except Exception as e:
        print(f"Error ingesting documents: {e}")
        return False

# RAG retrieval function
async def retrieve_context(query: str, n_results: int = 3) -> str:
    """Retrieve relevant context for a query"""
    try:
        # Generate query embedding
        query_embedding = embedding_model.encode([query])[0]
        
        # Query ChromaDB
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results
        )
        
        # Return concatenated documents
        if results["documents"] and results["documents"][0]:
            return "\n\n".join(results["documents"][0])
        else:
            return "No relevant context found."
            
    except Exception as e:
        print(f"Error retrieving context: {e}")
        return "Error retrieving context."

# Generate answer using RAG
async def generate_answer(question: str) -> str:
    """Generate answer using RAG approach"""
    try:
        # Get relevant context
        context = await retrieve_context(question)
        
        # Construct prompt with context
        prompt = f"""You are a helpful assistant. Use the following context to answer the question. 
If the context doesn't contain relevant information to answer the question, please say so clearly.

Context:
{context}

Question: {question}

Answer:"""
        
        # Get response from Groq
        completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",  # Updated model name
            temperature=0.7,
            max_tokens=1000
        )
        
        return completion.choices[0].message.content
        
    except Exception as e:
        print(f"Error generating answer: {e}")
        return f"Sorry, I encountered an error while generating the answer: {str(e)}"

@app.post("/ask", response_model=Answer)
async def ask_question(question: Question):
    """Ask a question and get an answer using RAG"""
    if not question.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        answer = await generate_answer(question.question)
        return Answer(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")

@app.post("/ingest")
async def ingest_docs(document_data: DocumentIngestion):
    """Ingest documents into the vector database"""
    if not document_data.texts or len(document_data.texts) == 0:
        raise HTTPException(status_code=400, detail="No documents provided")
    
    # Filter out empty texts
    valid_texts = [text.strip() for text in document_data.texts if text.strip()]
    
    if not valid_texts:
        raise HTTPException(status_code=400, detail="No valid documents provided")
    
    try:
        success = await ingest_documents(valid_texts)
        if success:
            return {"status": "success", "message": f"Ingested {len(valid_texts)} documents"}
        else:
            raise HTTPException(status_code=500, detail="Failed to ingest documents")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error ingesting documents: {str(e)}")

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "RAG Chatbot API is running", "status": "healthy"}

@app.get("/stats")
async def get_stats():
    """Get database statistics"""
    try:
        count = collection.count()
        return {"document_count": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting stats: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)