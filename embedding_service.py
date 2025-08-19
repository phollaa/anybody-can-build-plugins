import os
import openai
import tiktoken
from typing import List, Dict, Any, Optional

# Set your OpenAI API key via environment variable or directly here
openai.api_key = os.environ.get("OPENAI_API_KEY")

class EmbeddingService:
    def __init__(self, model: str = "text-embedding-3-small"):
        self.model = model
        # text-embedding-3 models use cl100k_base encoding
        self.encoding = tiktoken.get_encoding("cl100k_base")
        
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for a list of text chunks
        """
        if not texts:
            return []
            
        try:
            response = openai.Embedding.create(
                model=self.model,
                input=texts
            )
            return [data["embedding"] for data in response["data"]]
        except Exception as e:
            print(f"Error creating embeddings: {e}")
            raise
    
    def chunk_text(self, text: str, chunk_size: int = 1000, chunk_overlap: int = 100) -> List[str]:
        """
        Split text into chunks suitable for embedding
        """
        if not text:
            return []
            
        tokens = self.encoding.encode(text)
        chunks = []
        
        i = 0
        while i < len(tokens):
            # Extract chunk_size tokens
            chunk_end = min(i + chunk_size, len(tokens))
            chunk = self.encoding.decode(tokens[i:chunk_end])
            chunks.append(chunk)
            
            # Move forward by chunk_size - chunk_overlap
            i += chunk_size - chunk_overlap
            
        return chunks
        
    def process_document(self, document_text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict]:
        """
        Process a document by chunking it and creating embeddings
        Returns: List of dicts with text chunks, embeddings, and metadata
        """
        # Use a smaller chunk size for large documents
        token_count = len(self.encoding.encode(document_text))
        
        # Dynamically adjust chunk size based on document size
        chunk_size = 500 if token_count > 100000 else 1000
        chunk_overlap = 50 if token_count > 100000 else 100
        
        chunks = self.chunk_text(document_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        # Process embeddings in batches to avoid exceeding token limits
        # OpenAI's limit is 300k tokens per request
        # Use a safer batch size to ensure we stay under the limit
        batch_size = 500 # Reduced from 2500
        results = []
        
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i+batch_size]
            
            # Calculate total tokens in this batch to ensure we stay under limits
            batch_text = "\n".join(batch_chunks)
            batch_tokens = len(self.encoding.encode(batch_text))
            
            # If batch is too large, process in smaller sub-batches
            if batch_tokens > 250000:  # Safe margin below 300k limit
                sub_batch_size = max(1, batch_size // 2)
                sub_batches = [batch_chunks[j:j+sub_batch_size] for j in range(0, len(batch_chunks), sub_batch_size)]
                
                batch_embeddings = []
                for sub_batch in sub_batches:
                    sub_embeddings = self.create_embeddings(sub_batch)
                    batch_embeddings.extend(sub_embeddings)
            else:
                # Process normally if under the token limit
                batch_embeddings = self.create_embeddings(batch_chunks)
            
            for j, (chunk, embedding) in enumerate(zip(batch_chunks, batch_embeddings)):
                chunk_metadata = metadata.copy() if metadata else {}
                chunk_metadata["chunk_index"] = i + j
                
                results.append({
                    "text": chunk,
                    "embedding": embedding,
                    "metadata": chunk_metadata
                })
        
        return results