"""Generator component for creating responses."""
from abc import ABC, abstractmethod
from typing import Optional
from groq import Groq
import os

class Generator(ABC):
    """Abstract base class for response generation."""
    
    @abstractmethod
    async def generate_response(self, question: str, context: Optional[str] = None) -> str:
        """Generate a response to the question using the given context."""
        pass

class GroqGenerator(Generator):
    """Implementation of generator using Groq API."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize the Groq client."""
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY environment variable is required")
        self.client = Groq(api_key=self.api_key)
    
    async def generate_response(self, question: str, context: Optional[str] = None) -> str:
        """Generate a response using Groq."""
        try:
            # Construct prompt with context
            prompt = f"""You are a helpful assistant. Use the following context to answer the question. 
If the context doesn't contain relevant information to answer the question, please say so clearly.

Context:
{context or 'No context provided.'}

Question: {question}

Answer:"""
            
            # Get response from Groq
            completion = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.3-70b-versatile",
                temperature=0.7,
                max_tokens=1000
            )
            
            return completion.choices[0].message.content
            
        except Exception as e:
            print(f"Error generating response: {e}")
            return f"Sorry, I encountered an error while generating the answer: {str(e)}"
