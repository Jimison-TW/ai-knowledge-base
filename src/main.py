# main.py
# === 套件匯入區 ===
# FastAPI：建立 Web API 的主框架；UploadFile/File 處理上傳檔案；
# BackgroundTasks 讓耗時工作（如語音辨識）丟到背景非同步執行；HTTPException 回傳錯誤。
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware  # 處理跨來源請求（CORS），讓前端能呼叫此 API
from pydantic import BaseModel                       # 用來定義 API 的請求／回應資料格式並自動驗證
import shutil  # 檔案複製（把上傳的音檔寫入硬碟）
import os      # 路徑與檔案系統操作

# === 載入自訂模組 ===
# ai_engine：負責「語音轉文字」與「文字向量化」的 AI 引擎（吃顯卡）
# vector_store：負責把向量存進 ChromaDB、做語意搜尋的資料庫管理員
from ai_engine import ai_engine
from vector_store import vector_store

# === 建立 FastAPI 應用程式實例 ===
app = FastAPI(title="Windows 4070 專屬 AI 知識庫 API")

# === CORS 中介層設定 ===
# 允許任何來源／方法／標頭存取本 API（開發階段方便，正式環境建議收緊白名單）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === API 資料模型（Pydantic Schema）===
# QueryRequest：使用者送進來的查詢，只需要一個問題字串
class QueryRequest(BaseModel):
    question: str

# QueryResponse：API 回傳的結構，包含原問題、命中的相關片段、以及最終答案
class QueryResponse(BaseModel):
    question: str
    related_contexts: list[str]
    answer: str

# === 上傳暫存資料夾 ===
# 建立 ./uploaded_files 目錄存放暫存音檔；exist_ok=True 表示資料夾已存在也不報錯
UPLOAD_DIR = "./uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# === 背景處理函式 ===
# 在背景執行緒中完成「音檔 → 文字 → 向量入庫」的完整流程，避免讓使用者卡在上傳請求上等待。
def process_audio_background(file_path: str, file_name: str):
    try:
        # 1. 語音轉文字（Whisper 模型，吃顯卡）
        text = ai_engine.transcribe_audio(file_path)
        # 2. 把辨識結果切片、向量化後存入 ChromaDB 知識庫
        vector_store.add_document(text, source_name=file_name)
    except Exception as e:
        # 背景工作失敗時只印出錯誤（不會中斷主程式）
        print(f"❌ 背景處理失敗: {str(e)}")
    finally:
        # 無論成功或失敗，都刪除暫存音檔以釋放硬碟空間
        if os.path.exists(file_path):
            os.remove(file_path)

# === API 端點 1：上傳音檔 ===
# 接收前端上傳的音檔，存成暫存檔後丟到背景處理，立即回傳「已收件」訊息給使用者。
@app.post("/api/upload-audio")
async def upload_audio(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    # 副檔名檢查：只接受常見音訊格式，否則回傳 400 錯誤
    if not file.filename.lower().endswith(('.mp3', '.wav', '.m4a')):
        raise HTTPException(status_code=400, detail="僅支援 mp3, wav, m4a 格式")

    # 將上傳的檔案串流寫入本地暫存路徑
    temp_file_path = os.path.join(UPLOAD_DIR, f"temp_{file.filename}")
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # 把耗時的 AI 辨識排入背景任務，馬上回應使用者（非同步、不阻塞）
    background_tasks.add_task(process_audio_background, temp_file_path, file.filename)
    return {"message": f"音檔 {file.filename} 上傳成功，後端正在使用 4070 進行非同步 AI 辨識..."}

# === API 端點 2：知識庫查詢（RAG 核心）===
# 接收使用者問題，用語意搜尋從 ChromaDB 撈出最相關的片段，再組合成回答。
@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    # 在向量資料庫中找出語意最接近的前 3 筆文本片段
    contexts = vector_store.search_similar(request.question, top_k=3)

    # 若知識庫中找不到任何相關資料，直接回覆查無資料
    if not contexts:
        return QueryResponse(
            question=request.question,
            related_contexts=[],
            answer="本地知識庫中目前沒有找到與此問題相關的參考資料。"
        )

    # 把命中的片段組成條列字串，目前是「模擬回答」——
    # 真正的 RAG 下一步應該把這些片段＋問題丟給大語言模型（LLM）生成摘要答案。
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

# === 程式進入點 ===
# 直接執行此檔案時，用 uvicorn 啟動伺服器（127.0.0.1:8000）；reload=True 會在程式碼變動時自動重載。
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)