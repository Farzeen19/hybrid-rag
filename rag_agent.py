import json
import ollama
import chromadb
from backend.llm import generate
from flask import Flask,request,jsonify
from sklearn.metrics.pairwise import cosine_similarity



app=Flask(__name__)
with open("documents.json", "r", encoding="utf-8") as f:
    documents = json.load(f)


chroma_client = chromadb.Client()
chroma_client = chromadb.PersistentClient(path="CHROMA_DB_PATH")
collection = chroma_client.get_or_create_collection(
    name="rag_documents",
    metadata={"hnsw:space": "cosine"}
)

def chunk_text(text, chunk_size=100, overlap=20):
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]
        chunks.append(" ".join(chunk))
        start += chunk_size - overlap

    return chunks

existing_ids = set(collection.get(include=[])['ids'])
for doc in documents:
    chunks = chunk_text(doc["text"], chunk_size=100, overlap=20)

    for idx, chunk in enumerate(chunks):
        chunk_id = f"{doc['id']}_chunk_{idx}"
        if chunk_id in existing_ids:
            continue
        response = ollama.embeddings(
            model="mxbai-embed-large",
            prompt=chunk
        )

        embedding = response["embedding"]

        collection.add(
            ids=[f"{doc['id']}_chunk_{idx}"],
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[{
                "source": "documents.json",
                "doc_id": doc["id"],
                "chunk_id": idx
            }]
        )

@app.route('/search',methods=['POST'])
def search():
    data=request.get_json()
    user_query=data.get("query")

    if not user_query:
        return jsonify({"error":"Query is required"}),400
    
    query_embedding=ollama.embeddings(
        model="mxbai-embed-large",
        prompt=user_query)["embedding"]
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5,
        include=["documents", "embeddings", "distances"]
    )

    retrieved_docs = results["documents"][0]
    retrieved_embeddings = results["embeddings"][0]

    filtered = []
    scores=[]
    for doc, emb in zip(retrieved_docs, retrieved_embeddings):
        score = cosine_similarity(
            [query_embedding],
            [emb]
        )[0][0]

        if score >= 0.4:   
            filtered.append(doc)
            scores.append(float(score))

   
    context = "\n".join(filtered) if filtered else "No relevant context found."

    prompt = f"""
User Question:
{user_query}

Context:
{context}

Answer using only the context above.No extra commentary.
"""

    answer = generate(prompt)

    return jsonify({
        "query": user_query,
        "answer": answer
    })

if __name__ == "__main__":
    app.run(debug=True)

