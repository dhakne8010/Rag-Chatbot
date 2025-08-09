# RAG Chatbot

A modular RAG-based chatbot with pluggable components. This project implements a Retrieval-Augmented Generation (RAG) chatbot with a clean, modular architecture that allows for easy component replacement and extension.

## Architecture

The project is organized into the following components:

- **Database**: Vector database interface and implementation (currently using ChromaDB)
- **Retriever**: Document retrieval and embedding generation (using SentenceTransformers)
- **Generator**: Response generation interface (using Groq's LLM API)
- **Chat Interface**: FastAPI-based REST API

Each component is designed to be pluggable, allowing you to easily swap implementations or add new ones.

## Setup

1. Install Python 3.9 or later
2. Install dependencies:
   ```bash
   pip install -e .
   ```
3. Set your Groq API key:
   ```bash
   export GROQ_API_KEY=your-api-key-here
   ```

## Usage

1. Start the server:
   ```bash
   python main.py
   ```

2. Ingest documents:
   ```bash
   curl -X POST "http://localhost:8000/ingest" \
        -H "Content-Type: application/json" \
        -d '["Your document text here", "Another document text"]'
   ```

3. Ask questions:
   ```bash
   curl -X POST "http://localhost:8000/ask" \
        -H "Content-Type: application/json" \
        -d '{"question": "Your question here?"}'
   ```

## API Endpoints

- `POST /ingest`: Ingest documents into the vector store
  - Input: List of strings (documents)
  - Output: Success message with count of ingested documents

- `POST /ask`: Ask a question to the chatbot
  - Input: Question object with a "question" field
  - Output: Answer object with an "answer" field

## How It Works

1. Documents are embedded using sentence-transformers and stored in ChromaDB
2. When a question is asked:
   - The question is embedded
   - Similar documents are retrieved from ChromaDB
   - Retrieved context and question are sent to Groq
   - Groq generates a relevant answer based on the context

## Contributing

Feel free to open issues or submit pull requests with improvements.

## License

MIT License
