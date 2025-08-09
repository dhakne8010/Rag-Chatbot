"""Entry point for the RAG chatbot application."""
from rag_chatbot.main import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001, reload=True)
