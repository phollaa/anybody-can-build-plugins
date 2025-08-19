# RAG Web Server with OpenAI and ChromaDB

A Python web server that creates embeddings of code/documents and stores them in a ChromaDB vector database. It provides a retrieval-augmented generation (RAG) system using OpenAI models.

## Features

- Upload and embed documents or code files
- Store embeddings in ChromaDB vector database
- Query the system with natural language prompts
- Get contextually relevant responses using OpenAI's LLM

## Prerequisites

- Python 3.8+
- OpenAI API key

## Setup Instructions

1. Clone this repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Copy the environment variables template:
   ```bash
   cp .env.example .env
   ```

5. Edit `.env` and add your OpenAI API key

## Running the Server

Start the server with:

```bash
python app.py
```

The server will be available at http://localhost:5000

## API Endpoints

### Home
- `GET /`: Server status and available endpoints

### Document Management
- `POST /embed`: Upload and embed a document or code file
  - Form parameters (one of the following input methods is required):
    - `file`: A file to upload
    - `url`: URL to a document or GitHub repository
    - `repo_path`: Path to a local file or repository
  - Additional parameters:
    - `collection`: Collection name (default: "documents")
    - `source`: Source information (optional)
    - `description`: Document description (optional)
  - GitHub repository specific parameters:
    - `branch`: Specific branch, tag or commit to checkout (optional)
    - `auth_token`: GitHub authentication token for private repositories (optional)
    - `file_limit`: Maximum number of files to process, default is 100 (optional)
  - Response body (JSON):
    
    ```json
    {
      "success": true,
      "message": "Document processed and added to collection 'collection_name'",
      "document_chunks": 10,
      "document_ids": ["id1", "id2", ...],
      "source_type": "upload|url|github_repository|local_repository"
    }
    ```
    
  - Error response (JSON):
    
    ```json
    {
      "error": "Error message description"
    }
    ```

- `GET /collections`: List all vector store collections
  - Response body (JSON):
    
    ```json
    {
      "collections": ["documents", "code", "another_collection"]
    }
    ```

### Querying
- `POST /query`: Query the vector database and get a response
  - JSON body parameters:
    - `query`: The query text (required)
    - `collection`: Collection name to query (default: "documents")
    - `n_results`: Number of results to retrieve (default: 5)
    - `system_prompt`: Custom system prompt for the LLM (optional)
  - Response body (JSON):
    
    ```json
    {
      "response": "The AI-generated response based on the query and retrieved documents",
      "model": "gpt-3.5-turbo",
      "usage": {
        "prompt_tokens": 1234,
        "completion_tokens": 567,
        "total_tokens": 1801
      },
      "sources": [
        {
          "text": "Content of the first retrieved document",
          "metadata": {
            "source": "upload|url|github_repository|local_repository",
            "description": "Document description",
            "filename": "example.py",
            "chunk_index": 0,
            "additional_metadata": "..."
          }
        },
        {
          "text": "Content of the second retrieved document",
          "metadata": {
            "source": "upload|url|github_repository|local_repository",
            "description": "Document description",
            "filename": "example.py",
            "chunk_index": 1,
            "additional_metadata": "..."
          }
        }
      ],
      "distances": [0.123, 0.456]
    }
    ```
    
  - Error response (JSON):
    
    ```json
    {
      "error": "Error message description"
    }
    ```

## Example Usage

### Embedding Documents

#### Upload a file:
```bash
curl -X POST -F "file=@/path/to/your/document.txt" -F "collection=python_code" http://localhost:5000/embed
```

#### Embed from a URL:
```bash
curl -X POST -F "url=https://example.com/document.txt" -F "collection=web_docs" http://localhost:5000/embed
```

#### Embed from a GitHub repository:
```bash
# Basic GitHub repository embedding
curl -X POST -F "url=https://github.com/username/repository" -F "collection=github_code" http://localhost:5000/embed

# With branch selection
curl -X POST -F "url=https://github.com/username/repository" -F "branch=develop" -F "collection=github_code" http://localhost:5000/embed

# With authentication token (for private repositories)
curl -X POST -F "url=https://github.com/username/repository" -F "auth_token=your_github_token" -F "collection=github_code" http://localhost:5000/embed

# With file limit (default is 100)
curl -X POST -F "url=https://github.com/username/repository" -F "file_limit=50" -F "collection=github_code" http://localhost:5000/embed
```

#### Embed from a local repository:
```bash
curl -X POST -F "repo_path=/path/to/local/repository" -F "collection=local_code" http://localhost:5000/embed
```

### Querying the System

```bash
curl -X POST -H "Content-Type: application/json" -d '{
  "query": "How do I implement a binary search tree?",
  "collection": "python_code",
  "n_results": 3
}' http://localhost:5000/query
```

## Directory Structure

- `app.py`: Main Flask application
- `embedding_service.py`: Handles document embedding with OpenAI
- `vector_store.py`: Manages ChromaDB operations
- `rag_service.py`: Handles RAG functionality with OpenAI
- `uploads/`: Directory for temporary document storage
- `chroma_db/`: ChromaDB persistence directory