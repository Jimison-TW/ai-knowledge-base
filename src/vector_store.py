# vector_store.py
import chromadb
from uuid import uuid4
from ai_engine import ai_engine

'''
這個檔案負責儲存那些被轉成數字的文本
'''
class VectorStoreManager:
    def __init__(self):
        '''
        - 概念：這是本地端的向量資料庫（Vector Database）。
        普通的 SQL 資料庫（如 MySQL）只能用 WHERE text LIKE '%關鍵字%' 
        進行精準匹配；而向量資料庫是專門用來儲存剛剛那串「384 個浮點數陣列」，
        並且支援超高速的「空間距離檢索」。

        - 細節：PersistentClient 會在你的專案目錄下建立一個實體的 chroma_db 
        資料夾（裡面是 SQLite 驅動的二進位檔），即使後端關閉，你的知識庫資料
        依然存在硬碟裡。
        '''
        # 資料會自動儲存在專案目錄下的 ./chroma_db 資料夾中
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.client.get_or_create_collection(name="win_knowledge_base")

    def add_document(self, text: str, source_name: str):
        """將文本切片、轉成向量，並存入資料庫"""
        chunk_size = 200
        chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
        
        if not chunks:
            return

        # 透過 4070 顯卡計算向量
        embeddings = ai_engine.get_embeddings(chunks)
        
        ids = [str(uuid4()) for _ in chunks]
        metadatas = [{"source": source_name} for _ in chunks]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas
        )
        print(f"💾 [ChromaDB] 成功索引 {len(chunks)} 個文本片段，來源: {source_name}")

    def search_similar(self, query: str, top_k: int = 3) -> list[str]:
        """語意距離搜尋"""
        query_embedding = ai_engine.get_embeddings([query])[0]
        
        '''
        - 概念：這是 RAG 撈取資料的核心。

        - 細節：當使用者輸入問題「昨天開會講了什麼？」，
        系統會先把這句話轉成向量，然後丟進 collection.query。
        資料庫會在幾毫秒內，計算這個問題向量與資料庫裡成千上萬個
        文本向量之間的「夾角餘弦距離（Cosine Similarity）」，
        把最接近的前 3 筆文字（top_k=3）盲撈出來。
        '''
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        return results["documents"][0] if results["documents"] else []

vector_store = VectorStoreManager()