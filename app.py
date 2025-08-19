from flask import Flask, request, jsonify
import os
import uuid
from werkzeug.utils import secure_filename
import mimetypes
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from embedding_service import EmbeddingService
from vector_store import VectorStore
from rag_service import RAGService

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize services
embedding_service = EmbeddingService()
vector_store = VectorStore()
rag_service = RAGService()

@app.route('/')
def index():
    return jsonify({
        "status": "online",
        "endpoints": {
            "POST /embed": "Upload and embed documents/code from files, URLs, or local repositories",
            "POST /query": "Query against embedded documents/code",
            "GET /collections": "List all collections"
        },
        "embed_endpoint_options": {
            "file": "Upload a file directly",
            "url": "Provide a URL to a document to fetch and embed",
            "repo_path": "Provide a path to a local file or directory to embed"
        }
    })

@app.route('/embed', methods=['POST'])
def embed_document():
    collection_name = request.form.get('collection', 'documents')
    document_text = None
    metadata = {
        "source": request.form.get("source", "unknown"),
        "description": request.form.get("description", "")
    }
    
    # Process file upload if provided
    if 'file' in request.files and request.files['file'].filename != '':
        file = request.files['file']
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        # Read the file content
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'cp1252', 'ascii']
            document_text = None
            
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        document_text = f.read()
                    break  # If successful, stop trying encodings
                except UnicodeDecodeError:
                    continue
            
            # If all encodings failed, try binary mode for known binary formats
            if document_text is None:
                mime_type = mimetypes.guess_type(filename)[0]
                if mime_type and (mime_type.startswith('image/') or 
                                  mime_type.startswith('application/') or
                                  mime_type.startswith('audio/') or
                                  mime_type.startswith('video/')):
                    # Just get file size for binary files
                    file_size = os.path.getsize(file_path)
                    document_text = f"[Binary file: {filename}, size: {os.path.getsize(file_path)} bytes]"
                else:
                    return jsonify({"error": "File cannot be decoded with supported encodings"}), 400
                
            metadata.update({
                "filename": filename,
                "mime_type": mimetypes.guess_type(filename)[0] or "text/plain",
                "source": request.form.get("source", "upload")
            })
        except Exception as e:
            return jsonify({"error": f"Error processing file: {str(e)}"}), 400
    
    # Process URL if provided
    elif 'url' in request.form and request.form['url']:
        import requests
        url = request.form['url']
        
        # Check if it's a GitHub repository URL
        is_github_repo = False
        if 'github.com' in url and not url.endswith(('.txt', '.md', '.py', '.js', '.html', '.css', '.json')):
            is_github_repo = True
            
        try:
            if is_github_repo:
                try:
                    import git
                except ImportError:
                    return jsonify({"error": "GitPython library not installed. Install with 'pip install gitpython'"}), 500
                    
                import tempfile
                import shutil
                import os
                import fnmatch
                
                # Extract parameters
                branch = request.form.get('branch')  # Branch to clone, optional
                auth_token = request.form.get('auth_token')  # GitHub auth token, optional
                file_limit = int(request.form.get('file_limit', 100))  # Limit on files to process
                
                # Extract owner and repo from URL: https://github.com/owner/repo
                url_parts = url.rstrip('/').split('/')
                if len(url_parts) >= 5 and url_parts[2] == 'github.com':
                    owner = url_parts[3]
                    repo = url_parts[4]
                    
                    # Create a temp directory for the clone
                    temp_dir = tempfile.mkdtemp()
                    try:
                        # Construct clone URL with authentication if provided
                        if auth_token:
                            clone_url = f"https://{auth_token}@github.com/{owner}/{repo}.git"
                        else:
                            clone_url = f"https://github.com/{owner}/{repo}.git"
                        
                        try:
                            # Clone the repository
                            repo_obj = git.Repo.clone_from(clone_url, temp_dir)
                            
                            # Checkout specific branch if provided
                            if branch:
                                try:
                                    repo_obj.git.checkout(branch)
                                except git.GitCommandError as e:
                                    # If branch checkout fails, try as a tag or commit
                                    try:
                                        repo_obj.git.checkout(branch)
                                    except git.GitCommandError:
                                        return jsonify({"error": f"Branch, tag or commit '{branch}' not found"}), 400
                        except git.GitCommandError as e:
                            error_msg = str(e).lower()
                            if "authentication failed" in error_msg or "could not read username" in error_msg:
                                return jsonify({"error": "Authentication failed. Provide a valid auth_token for private repositories"}), 401
                            elif "repository not found" in error_msg:
                                return jsonify({"error": "Repository not found. It may be private or doesn't exist"}), 404
                            else:
                                return jsonify({"error": f"Git error: {str(e)}"}), 400
                        
                        # Find relevant files
                        file_contents = []
                        file_count = 0
                        repo_files = []
                        
                        # Priority files first (README, etc.)
                        priority_patterns = ['README*', 'LICENSE*', '*.md', 'docs/*', '*.py', '*.js', '*.html', '*.css']
                        common_ignore_dirs = ['.git', 'node_modules', 'venv', 'env', '__pycache__', 'build', 'dist']
                        
                        # First pass - collect priority files
                        for root, dirs, files in os.walk(temp_dir):
                            # Skip common directories to ignore
                            dirs[:] = [d for d in dirs if d not in common_ignore_dirs]
                            
                            for filename in files:
                                if file_count >= file_limit:
                                    break
                                    
                                file_path = os.path.join(root, filename)
                                rel_path = os.path.relpath(file_path, temp_dir)
                                
                                # Skip binary and very large files
                                if os.path.getsize(file_path) > 1000000:  # Skip files > 1MB
                                    continue
                                
                                # Check if file matches priority patterns
                                is_priority = False
                                for pattern in priority_patterns:
                                    if fnmatch.fnmatch(rel_path, pattern):
                                        is_priority = True
                                        break
                                        
                                repo_files.append((file_path, rel_path, is_priority))
                        
                        # Sort by priority
                        repo_files.sort(key=lambda x: (0 if x[2] else 1, x[1]))
                        
                        # Read files
                        for file_path, rel_path, is_priority in repo_files[:file_limit]:
                            try:
                                # Try different encodings
                                encodings = ['utf-8', 'latin-1', 'cp1252']
                                content = None
                                
                                for encoding in encodings:
                                    try:
                                        with open(file_path, 'r', encoding=encoding) as f:
                                            content = f.read()
                                        break
                                    except UnicodeDecodeError:
                                        continue
                                
                                if content:
                                    file_contents.append(f"--- {rel_path} ---\n{content}")
                                    file_count += 1
                            except Exception:
                                # Skip problematic files
                                continue
                        
                        document_text = "\n\n".join(file_contents)
                        if not document_text:
                            document_text = f"[GitHub repository: {owner}/{repo}]"
                        
                        metadata.update({
                            "github_repo": f"{owner}/{repo}",
                            "url": url,
                            "branch": branch or repo_obj.active_branch.name,
                            "file_count": file_count,
                            "source": "github_repository"
                        })
                    finally:
                        # Clean up - remove temp directory
                        shutil.rmtree(temp_dir, ignore_errors=True)
                else:
                    return jsonify({"error": "Invalid GitHub repository URL"}), 400
            else:
                # Handle regular URL
                response = requests.get(url)
                response.raise_for_status()
                document_text = response.text
                
                metadata.update({
                    "url": url,
                    "source": request.form.get("source", "url")
                })
        except requests.exceptions.RequestException as e:
            return jsonify({"error": f"Failed to fetch URL: {str(e)}"}), 400
        except Exception as e:
            return jsonify({"error": f"Unexpected error: {str(e)}"}), 500
    
    # Process local repository path if provided
    elif 'repo_path' in request.form and request.form['repo_path']:
        repo_path = request.form['repo_path']
        if not os.path.exists(repo_path):
            return jsonify({"error": "Repository path does not exist"}), 400
        
        try:
            # For simplicity, we're just handling a single file or directory
            # More complex repository processing would require additional logic
            if os.path.isfile(repo_path):
                with open(repo_path, 'r', encoding='utf-8') as f:
                    document_text = f.read()
                filename = os.path.basename(repo_path)
            else:
                # For directories, concatenate all text files (simplified approach)
                import glob
                text_files = []
                for ext in ['.txt', '.py', '.js', '.html', '.css', '.md', '.json']:
                    text_files.extend(glob.glob(f"{repo_path}/**/*{ext}", recursive=True))
                
                content_parts = []
                for file_path in text_files[:100]:  # Limit to prevent processing too many files
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            content_parts.append(f"--- {os.path.relpath(file_path, repo_path)} ---\n{f.read()}")
                    except UnicodeDecodeError:
                        # Skip binary files or files with encoding issues
                        continue
                
                document_text = "\n\n".join(content_parts)
                filename = os.path.basename(os.path.normpath(repo_path))
            
            metadata.update({
                "repo_path": repo_path,
                "filename": filename,
                "source": request.form.get("source", "local_repository")
            })
        except Exception as e:
            return jsonify({"error": f"Failed to process repository: {str(e)}"}), 400
    
    # If no valid input was provided
    else:
        return jsonify({
            "error": "No valid input provided. Please provide either 'file', 'url', or 'repo_path'"
        }), 400
    
    # Process document (chunk and create embeddings)
    try:
        processed_chunks = embedding_service.process_document(document_text, metadata)
        
        # Add to vector store
        doc_ids = vector_store.add_documents(collection_name, processed_chunks)
        
        return jsonify({
            "success": True,
            "message": f"Document processed and added to collection '{collection_name}'",
            "document_chunks": len(processed_chunks),
            "document_ids": doc_ids,
            "source_type": metadata.get("source", "unknown")
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/collections', methods=['GET'])
def list_collections():
    collections = vector_store.get_collections()
    return jsonify({
        "collections": [coll.name for coll in collections]
    })

@app.route('/query', methods=['POST'])
def query_documents():
    # Get request data
    data = request.json
    
    if not data or not data.get('query'):
        return jsonify({"error": "Query is required"}), 400
        
    query = data.get('query')
    collection_name = data.get('collection', 'documents')
    n_results = data.get('n_results', 5)
    system_prompt = data.get('system_prompt')
    
    try:
        # Create embedding for the query
        query_embedding = embedding_service.create_embeddings([query])[0]
        
        # Query the vector store
        results = vector_store.query(
            collection_name=collection_name,
            query_embedding=query_embedding,
            n_results=n_results
        )
        
        if not results['documents'][0]:
            return jsonify({
                "response": "No relevant documents found",
                "documents": []
            })
        
        # Extract the text from the results
        context_docs = results['documents'][0]
        
        # Generate response with RAG
        rag_response = rag_service.generate_response(
            query=query,
            context_docs=context_docs,
            system_prompt=system_prompt
        )
        
        # Add documents to response for transparency
        response_with_sources = {
            **rag_response,
            "sources": [
                {
                    "text": doc,
                    "metadata": meta
                } for doc, meta in zip(results['documents'][0], results['metadatas'][0])
            ],
            "distances": results['distances'][0] if 'distances' in results else None
        }
        
        return jsonify(response_with_sources)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)