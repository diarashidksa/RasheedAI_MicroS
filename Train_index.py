# ====== IMPORTS ======
from dotenv import load_dotenv
import os
import datetime
import pickle
import faiss
import io
import threading
import time
from flask import Flask, render_template, request, jsonify, redirect, url_for
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
from docx import Document
from pymongo import MongoClient
import base64

# ====== LOAD ENV VARIABLES ======
load_dotenv()
MONGO_URI = os.getenv("MONGO_URI")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # Keep this in case we use OpenAI embeddings

# ====== CONFIG ======
MODEL_NAME = "all-MiniLM-L6-v2"
HOST = '0.0.0.0'
PORT = 5001

# ====== MONGODB CONFIG ======
client = MongoClient(MONGO_URI)
db = client["rasheed_rag_db"]
documents_collection = db["documents"]
index_collection = db["faiss_index"]
status_collection = db["training_status"]

# ====== APP INIT ======
app = Flask(__name__)

# ====== GLOBALS ======
index = None
documents_list = []
doc_mapping = {}
embedder = SentenceTransformer(MODEL_NAME)


# ====== UTILITIES ======
def load_txt(content):
    """Loads content from a .txt file."""
    return content.strip()


def load_pdf(data):
    """Loads content from a .pdf file."""
    try:
        reader = PdfReader(io.BytesIO(data))
        parts = []
        for p in reader.pages:
            txt = p.extract_text() or ""
            if txt.strip():
                parts.append(txt)
        return "\n".join(parts)
    except Exception:
        return ""


def load_docx(data):
    """Loads content from a .docx file."""
    try:
        doc = Document(io.BytesIO(data))
        return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    except Exception:
        return ""


def load_index_from_mongo():
    """Loads FAISS index and documents from MongoDB."""
    global index, documents_list, doc_mapping
    try:
        index_doc = index_collection.find_one({})
        if index_doc and index_doc.get('index_data'):
            index_bytes = base64.b64decode(index_doc['index_data'])
            doc_mapping = pickle.loads(base64.b64decode(index_doc['doc_mapping']))
            index = faiss.deserialize_index(index_bytes)

            documents_list = [item['content'] for item in doc_mapping.values()]
            print("FAISS index and documents loaded from MongoDB.")
        else:
            index, documents_list, doc_mapping = None, [], {}
            print("No FAISS index found in MongoDB. Starting with empty index.")
    except Exception as e:
        print(f"Error loading index from MongoDB: {e}")
        index, documents_list, doc_mapping = None, [], {}


def run_indexing_process():
    """Rebuilds the FAISS index from files in MongoDB."""
    global index, documents_list, doc_mapping

    print("Starting FAISS index build from MongoDB...")

    try:
        status_collection.update_one({}, {"$set": {"status": "in_progress", "timestamp": datetime.datetime.now()}},
                                     upsert=True)

        all_docs_cursor = documents_collection.find({})
        all_docs = list(all_docs_cursor)

        doc_mapping = {}
        for doc in all_docs:
            doc_mapping[doc['filename']] = {
                'content': doc['content'],
                'mtime': doc['mtime'],
                'extension': doc['extension'],
                'size': doc['size'],
                'date': doc['date']
            }

        documents_list = [item['content'] for item in doc_mapping.values()]

        index_dimension = embedder.get_sentence_embedding_dimension()
        index = faiss.IndexFlatL2(index_dimension)

        if documents_list:
            embeddings = embedder.encode(documents_list, convert_to_numpy=True, normalize_embeddings=True)
            index.add(embeddings)

        # Serialize index and mapping to MongoDB
        index_bytes = faiss.serialize_index(index)
        doc_mapping_bytes = pickle.dumps(doc_mapping)

        index_collection.update_one({}, {"$set": {
            "index_data": base64.b64encode(index_bytes),
            "doc_mapping": base64.b64encode(doc_mapping_bytes)
        }}, upsert=True)

        status_collection.update_one({}, {
            "$set": {"status": "completed", "last_trained": datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}},
                                     upsert=True)
        print("FAISS index built and saved to MongoDB.")

    except Exception as e:
        print(f"Error building FAISS index from MongoDB: {e}")
        status_collection.update_one({}, {"$set": {"status": "failed", "error": str(e)}}, upsert=True)


# ====== ROUTES ======
@app.route("/")
def index_redirect():
    return redirect(url_for('training_dashboard'))


@app.route("/training")
def training_dashboard():
    files_data = list(documents_collection.find({}, {"_id": 0}))
    total_size_kb = sum(file['size'] for file in files_data) if files_data else 0
    last_trained = status_collection.find_one({})
    last_trained = last_trained['last_trained'] if last_trained and 'last_trained' in last_trained else "N/A"
    return render_template("training.html", files=files_data, total_size=total_size_kb, last_trained=last_trained)


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files or request.files["file"].filename == "":
        return jsonify({"status": "error", "message": "No file selected."})

    file = request.files["file"]
    filename = file.filename
    file_data = file.read()

    ext = filename.lower().split(".")[-1]

    content = ""
    if ext == "txt":
        content = load_txt(file_data.decode("utf-8", errors='ignore'))
    elif ext == "pdf":
        content = load_pdf(file_data)
    elif ext == "docx":
        content = load_docx(file_data)

    if content:
        documents_collection.update_one(
            {"filename": filename},
            {"$set": {
                "filename": filename,
                "content": content,
                "size": len(file_data) / 1024,
                "mtime": datetime.datetime.now().isoformat(),
                "date": datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                "extension": ext
            }},
            upsert=True
        )
        return jsonify({"status": "success", "message": f"File '{filename}' uploaded successfully."})

    return jsonify({"status": "error", "message": "Unsupported file format or empty file."})


@app.route("/train")
def train():
    try:
        threading.Thread(target=run_indexing_process, daemon=True).start()
        return jsonify({"message": "Indexing started."})
    except Exception as e:
        return jsonify({"error": str(e)})


@app.route("/check_status")
def check_status():
    status = status_collection.find_one({})
    if status and 'status' in status:
        return jsonify({
            "status": status['status'],
            "last_trained": status.get('last_trained', "N/A")
        })
    return jsonify({"status": "not_started", "last_trained": "N/A"})


@app.route("/delete/<filename>", methods=["POST"])
def delete_file(filename):
    try:
        documents_collection.delete_one({"filename": filename})
        return jsonify({"status": "success", "message": f"File '{filename}' deleted."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


@app.route("/delete_all", methods=["POST"])
def delete_all():
    try:
        documents_collection.delete_many({})
        index_collection.delete_one({})
        status_collection.delete_one({})
        return jsonify({"status": "success", "message": "All files and index data deleted."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


# ====== MAIN ======
if __name__ == "__main__":
    load_index_from_mongo()
    app.run(host=HOST, port=PORT, debug=True, threaded=True)
