# vector_store.py
# === 套件匯入區 ===
import chromadb              # ChromaDB：本地端向量資料庫
from uuid import uuid4       # 產生唯一 ID，作為每個文本片段的主鍵
from ai_engine import ai_engine  # 共用的 AI 引擎，這裡用它把文字轉成向量

'''
這個檔案負責儲存那些被轉成數字的文本
'''
# === 向量資料庫管理員類別 ===
# 封裝 ChromaDB 的連線、寫入與查詢，對外提供簡單的「存文件」「搜尋」兩個方法。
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
        # --- 建立資料庫連線 ---
        # PersistentClient：資料會自動儲存在專案目錄下的 ./chroma_db 資料夾（持久化到硬碟）
        self.client = chromadb.PersistentClient(path="./chroma_db")
        # 取得（或在不存在時建立）名為 win_knowledge_base 的集合（collection，類似 SQL 的資料表）
        self.collection = self.client.get_or_create_collection(name="win_knowledge_base")

    # === 方法 1：新增文件 ===
    def add_document(self, text: str, source_name: str):
        """將文本切片、轉成向量，並存入資料庫"""
        # --- 文本切片 ---
        # 把長文本每 200 字切成一塊（chunk），方便檢索時精準定位段落
        chunk_size = 200
        chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

        # 空文本直接略過，避免存入空資料
        if not chunks:
            return

        # --- 向量化 ---
        # 透過 4070 顯卡把每個片段轉成 384 維向量
        embeddings = ai_engine.get_embeddings(chunks)

        # --- 組裝中繼資料 ---
        ids = [str(uuid4()) for _ in chunks]                       # 每個片段一個唯一 ID
        metadatas = [{"source": source_name} for _ in chunks]      # 記錄來源檔名，方便日後追溯

        # --- 寫入資料庫 ---
        # 同時存入 ID、向量、原始文字與中繼資料，四者一一對應
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas
        )
        print(f"💾 [ChromaDB] 成功索引 {len(chunks)} 個文本片段，來源: {source_name}")

    # === 方法 2：語意搜尋 ===
    def search_similar(self, query: str, top_k: int = 3) -> list[str]:
        """語意距離搜尋"""
        # 先把使用者的問題也轉成向量（取第 0 筆，因為只傳了一個問題）
        query_embedding = ai_engine.get_embeddings([query])[0]
        
        '''
        - 概念：這是 RAG 撈取資料的核心。

        - 細節：當使用者輸入問題「昨天開會講了什麼？」，
        系統會先把這句話轉成向量，然後丟進 collection.query。
        資料庫會在幾毫秒內，計算這個問題向量與資料庫裡成千上萬個
        文本向量之間的「夾角餘弦距離（Cosine Similarity）」，
        把最接近的前 3 筆文字（top_k=3）盲撈出來。
        '''
        # 用問題向量在資料庫中找出距離最近的 top_k 筆片段
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        # query 回傳的 documents 是巢狀清單（對應多個查詢），取第 0 筆；查無結果則回傳空清單
        return results["documents"][0] if results["documents"] else []

# === 建立全域單例 ===
# 模組匯入時即建立資料庫連線，全專案共用同一個管理員實例
vector_store = VectorStoreManager()