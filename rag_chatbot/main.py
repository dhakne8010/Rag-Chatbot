"""Main entry point for the RAG chatbot application."""
import os
from dotenv import load_dotenv
from rag_chatbot.components.database import ChromaVectorDB
from rag_chatbot.components.retriever import EmbeddingRetriever
from rag_chatbot.components.generator import GroqGenerator
from rag_chatbot.components.chat_interface import ChatInterface

# Load environment variables
load_dotenv()

# Initialize components
db = ChromaVectorDB()
retriever = EmbeddingRetriever(db)
generator = GroqGenerator()

# Create the chat interface
chat_interface = ChatInterface(db, retriever, generator)
app = chat_interface.app

if __name__ == "__main__":
    chat_interface.run()
