# main.py
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import shutil
import os

from ai_engine import ai_engine
from vector_store import vector_store

app = FastAPI(title="Windows 4070 專屬 AI 知識庫 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    question: str
    related_contexts: list[str]
    answer: str

UPLOAD_DIR = "./uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def process_audio_background(file_path: str, file_name: str):
    try:
        # 1. 語音轉文字
        text = ai_engine.transcribe_audio(file_path)
        # 2. 存入向量資料庫
        vector_store.add_document(text, source_name=file_name)
    except Exception as e:
        print(f"❌ 背景處理失敗: {str(e)}")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

@app.post("/api/upload-audio")
async def upload_audio(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename.lower().endswith(('.mp3', '.wav', '.m4a')):
        raise HTTPException(status_code=400, detail="僅支援 mp3, wav, m4a 格式")

    temp_file_path = os.path.join(UPLOAD_DIR, f"temp_{file.filename}")
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    background_tasks.add_task(process_audio_background, temp_file_path, file.filename)
    return {"message": f"音檔 {file.filename} 上傳成功，後端正在使用 4070 進行非同步 AI 辨識..."}

@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    contexts = vector_store.search_similar(request.question, top_k=3)
    
    if not contexts:
        return QueryResponse(
            question=request.question,
            related_contexts=[],
            answer="本地知識庫中目前沒有找到與此問題相關的參考資料。"
        )

    context_str = "\n".join([f"- {c}" for c in contexts])
    simulated_answer = (
        f"【RAG 語意檢檢索命中！】\n以下是從您的本地語音知識庫中撈出來的核心片段：\n{context_str}\n\n"
        f"🤖 [4070 加速提示] 系統已成功精準定位知識庫！下一步只要串接大語言模型（如 OpenAI 或是本地 Ollama），就能把這些片段組合成完美的摘要回答囉。"
    )

    return QueryResponse(
        question=request.question,
        related_contexts=contexts,
        answer=simulated_answer
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)