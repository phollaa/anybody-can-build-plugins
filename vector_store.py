import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import os

class VectorStore:
    def __init__(self, persist_directory: str = "chroma_db"):
        """Initialize ChromaDB client with persistence"""
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_directory)
        
    def create_or_get_collection(self, collection_name: str = "documents"):
        """Create or get a collection"""
        try:
            return self.client.get_collection(collection_name)
        except:
            return self.client.create_collection(collection_name)
    
    def add_documents(self, collection_name: str, documents: List[Dict[str, Any]], 
                      ids: Optional[List[str]] = None) -> List[str]:
        """
        Add documents to the vector store
        
        Args:
            collection_name: Name of the collection
            documents: List of document dicts with 'text', 'embedding', and 'metadata'
            ids: Optional list of IDs for the documents
            
        Returns:
            List of document IDs
        """
        collection = self.create_or_get_collection(collection_name)
        
        # Generate IDs if not provided
        if ids is None:
            import uuid
            ids = [str(uuid.uuid4()) for _ in range(len(documents))]
            
        # Extract components from documents
        texts = [doc["text"] for doc in documents]
        embeddings = [doc["embedding"] for doc in documents]
        metadatas = [doc["metadata"] for doc in documents]
        
        # Add to collection
        collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        return ids
    
    def query(self, collection_name: str, query_embedding: List[float], 
              n_results: int = 5) -> Dict[str, Any]:
        """
        Query the vector store using an embedding
        
        Args:
            collection_name: Name of the collection
            query_embedding: The query embedding vector
            n_results: Number of results to return
            
        Returns:
            Dictionary with query results
        """
        collection = self.create_or_get_collection(collection_name)
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        return results
    
    def get_collections(self):
        """Get list of all collections"""
        return self.client.list_collections()
    
    def delete_collection(self, collection_name: str):
        """Delete a collection"""
        self.client.delete_collection(collection_name)