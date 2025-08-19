import os
import openai
from typing import List, Dict, Any, Optional

# Set your OpenAI API key via environment variable or directly here
openai.api_key = os.environ.get("OPENAI_API_KEY")

class RAGService:
    def __init__(self, model: str = "gpt-5"):
        self.model = model
    
    def generate_response(self, query: str, context_docs: List[str], 
                         system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate a response using context documents and a query
        
        Args:
            query: The user's query
            context_docs: List of context documents
            system_prompt: Optional system prompt to guide the model
            
        Returns:
            Dictionary with the generated response
        """
        # Default system prompt if none provided
        if system_prompt is None:
            system_prompt = """You are an assistant that answers questions based on the provided context. 
            Use only the information from the context to answer the question. 
            If you don't know the answer based on the context, say "I don't have enough information to answer this question."
            Cite specific parts of the context when relevant."""
            
        # Combine context documents
        context = "\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(context_docs)])
        
        # Create messages for the conversation
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context information:\n\n{context}\n\nQuestion: {query}"}
        ]
        
        try:
            # Generate response from OpenAI
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,  # Lower temperature for more factual responses
                max_completion_tokens=1000
            )
            
            return {
                "response": response["choices"][0]["message"]["content"],
                "model": self.model,
                "usage": response["usage"]
            }
            
        except Exception as e:
            print(f"Error generating response: {e}")
            raise