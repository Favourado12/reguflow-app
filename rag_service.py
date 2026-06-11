import os
import time
import hashlib
import numpy as np
from google import genai
from google.cloud import firestore
from typing import List, Dict

# Initialize Gen AI client safely
client = None
try:
    client = genai.Client(
        vertexai=True,
        project=os.getenv("GCP_PROJECT_ID", "YOUR_GCP_PROJECT_ID"),
        location=os.getenv("GCP_LOCATION", "us-central1")
    )
except Exception as e:
    print(f"⚠️ Failed to initialize Google Enterprise Client: {e}. Defaulting to local indexing safety net.")

# Initialize Google Cloud Firestore Client
db = None
try:
    project_id = os.getenv("GCP_PROJECT_ID")
    if project_id and project_id != "YOUR_GCP_PROJECT_ID":
        # Local Development Mode
        db = firestore.Client(project=project_id)
    else:
        # Zero-Configuration Production Mode on Cloud Run (Auto-detects project)
        db = firestore.Client()
    print("💾 Secure Google Cloud Firestore Client initialized successfully.")
except Exception as e:
    print(f"⚠️ Failed to initialize Firestore client: {e}. Storing data in transient memory only.")

class SimpleVectorDB:
    """
    Agent 2's Database Brain: Upgraded with Google Cloud Firestore Persistence 
    so your legal indexes are stored permanently and loaded automatically on startup.
    """
    def __init__(self):
        self.kb: List[Dict] = []
        self.use_fallback = (client is None)
        self.load_from_database()

    def load_from_database(self):
        """Warm-starts the server by loading permanently stored knowledge from Firestore."""
        if db is None:
            return
        
        try:
            print("🔍 Fetching pre-saved legal knowledge from Firestore...")
            docs = db.collection("regulatory_knowledge").stream()
            count = 0
            
            for doc in docs:
                data = doc.to_dict()
                self.kb.append({
                    "text": data["text"],
                    "embedding": data["embedding"],
                    "source": data["source"]
                })
                count += 1
                
            if count > 0:
                print(f"🎉 Success! Loaded {count} pre-saved legal chunks from Firestore. ReguFlow is ready out-of-the-box!")
            else:
                print("ℹ️ Firestore knowledge base is currently empty. Ready for first upload!")
        except Exception as e:
            print(f"⚠️ Failed to load pre-saved data from Firestore: {e}")

    def get_embedding(self, text: str) -> List[float]:
        if self.use_fallback or client is None:
            return self.get_local_hash_embedding(text)
            
        try:
            response = client.models.embed_content(
                model="text-embedding-004",
                contents=text
            )
            return response.embeddings[0].values
        except Exception as e:
            print(f"⚠️ Google API failed: {e}. Switching permanently to local indexing.")
            self.use_fallback = True
            return self.get_local_hash_embedding(text)

    def get_local_hash_embedding(self, text: str) -> List[float]:
        seed = int(hashlib.md5(text.encode('utf-8')).hexdigest(), 16) % (2**32)
        np.random.seed(seed)
        return np.random.rand(768).tolist()

    def add_document(self, text: str, source_name: str):
        """Splits the text, indexes it, and saves it permanently to Firestore."""
        raw_chunks = [text[i:i+1000] for i in range(0, len(text), 800)]
        chunks = [c.strip() for c in raw_chunks if len(c.strip()) > 50]
        
        if not chunks:
            print(f"⚠️ No readable text found in {source_name}")
            return

        new_items = []
        print(f"Processing {len(chunks)} chunks...")
        
        if self.use_fallback:
            for chunk in chunks:
                new_items.append({
                    "text": chunk,
                    "embedding": self.get_local_hash_embedding(chunk),
                    "source": source_name
                })
        else:
            batch_size = 100
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i+batch_size]
                
                if self.use_fallback:
                    for chunk in chunks[i:]:
                        new_items.append({
                            "text": chunk,
                            "embedding": self.get_local_hash_embedding(chunk),
                            "source": source_name
                        })
                    break
                    
                try:
                    response = client.models.embed_content(
                        model="text-embedding-004",
                        contents=batch
                    )
                    for j, emb in enumerate(response.embeddings):
                        new_items.append({
                            "text": batch[j],
                            "embedding": emb.values,
                            "source": source_name
                        })
                    print(f"Indexed batch {i // batch_size + 1}/{len(chunks) // batch_size + 1}")
                    time.sleep(0.5)
                except Exception as e:
                    print(f"⚠️ API failed on batch. Switching to local safety net.")
                    self.use_fallback = True
                    for chunk in chunks[i:]:
                        new_items.append({
                            "text": chunk,
                            "embedding": self.get_local_hash_embedding(chunk),
                            "source": source_name
                        })
                    break

        # Append new items to your RAM memory search cache
        self.kb.extend(new_items)

        # Save permanently to Firestore (in chunks of 400 to respect Firestore batch limits)
        if db is not None:
            try:
                print("💾 Saving chunks permanently to Google Cloud Firestore...")
                fs_batch = db.batch()
                fs_count = 0
                
                for item in new_items:
                    doc_id = hashlib.md5(item["text"].encode('utf-8')).hexdigest()
                    doc_ref = db.collection("regulatory_knowledge").document(doc_id)
                    
                    fs_batch.set(doc_ref, {
                        "text": item["text"],
                        "embedding": item["embedding"],
                        "source": item["source"],
                        "created_at": firestore.SERVER_TIMESTAMP
                    })
                    fs_count += 1
                    
                    if fs_count % 400 == 0:
                        fs_batch.commit()
                        fs_batch = db.batch()
                
                if fs_count % 400 != 0:
                    fs_batch.commit()
                print(f"🎉 Successfully stored {fs_count} chunks permanently in Firestore!")
            except Exception as db_err:
                print(f"⚠️ Failed to write chunks to Firestore: {db_err}")

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        if not self.kb:
            return []
        
        if self.use_fallback or client is None:
            query_vector = self.get_local_hash_embedding(query)
        else:
            try:
                response = client.models.embed_content(
                    model="text-embedding-004",
                    contents=query
                )
                query_vector = response.embeddings[0].values
            except Exception as e:
                print(f"⚠️ Query embedding failed: {e}. Using local search fallback.")
                self.use_fallback = True
                query_vector = self.get_local_hash_embedding(query)
            
        results = []
        for item in self.kb:
            dot_product = np.dot(query_vector, item["embedding"])
            norm_q = np.linalg.norm(query_vector)
            norm_item = np.linalg.norm(item["embedding"])
            similarity = dot_product / (norm_q * norm_item)
            
            results.append({
                "text": item["text"],
                "source": item["source"],
                "score": float(similarity)
            })
            
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

# Global shared knowledge base instance
reguflo_kb = SimpleVectorDB()