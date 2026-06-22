# ai_engine.py
# === 套件匯入區 ===
import torch                                          # PyTorch：深度學習框架，負責張量運算與 GPU 加速
from transformers import pipeline                     # Hugging Face：一鍵建立 AI 模型管線（此處用於語音辨識）
from sentence_transformers import SentenceTransformer # 文字向量化（Embedding）模型
import os                                             # 設定環境變數、檢查檔案路徑
import gc                                             # 垃圾回收，手動釋放記憶體

# === AI 引擎類別 ===
# 集中管理兩個吃顯卡的模型：Whisper（語音轉文字）與 Embedding（文字向量化）。
class AIEngine:
    def __init__(self):
        # --- 裝置偵測與顯卡記憶體優化 ---
        # 🔗 強制驅動你的 NVIDIA RTX 4070
        if torch.cuda.is_available():
            self.device = "cuda"
            # 🧹 強制回收 Python 垃圾物件，釋放記憶體
            gc.collect()
            # 🧹 清空 PyTorch 已快取但未使用的顯存
            torch.cuda.empty_cache()
            # ⚙️ 啟用可擴展記憶體分段，防止 Windows 上的虛假 OOM（記憶體不足錯誤）
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            torch.cuda.set_per_process_memory_fraction(1.0, 0) # 允許此程式使用全部顯存
        else:
            # 沒有 CUDA 顯卡時退回使用 CPU（速度較慢）
            self.device = "cpu"

        print(f"\n🔥 [AI Engine] 初始化成功！已成功驅動顯示卡: 【{torch.cuda.get_device_name(0).upper()}】")

        # --- 精度設定 ---
        # 4070 支援 float16（半精度），運算速度會翻倍且極省顯存；CPU 則用標準的 float32
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        
        print("⏳ 正在載入 OpenAI Whisper 語音轉文字模型...")
        '''
        === pipeline ===
        - 概念：這是 Hugging Face 官方出的「一鍵生成管線」。
        它把極度複雜的音訊特徵提取（FFT 轉換）、神經網路解碼、
        文字生成，全部封裝成一個簡單的 function。

        - 細節：我們指定了 openai/whisper-tiny（OpenAI 開源的
        神級語音辨識模型模型），並傳入 device="cuda" 與 
        torch_dtype=torch.float16。這行是在告訴 PyTorch：
        「請用半精度（Float16）把模型塞進 4070 Ti 的顯存裡，
        我要用顯卡全速進行語音辨識。」
        '''
        # 建立語音辨識（STT, Speech-To-Text）管線
        self.stt_pipeline = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-tiny",
            device=self.device,
            dtype=dtype
        )

        # 再次清理，確保載入第二個模型時有乾淨的緩衝空間
        if self.device == "cuda":
            torch.cuda.empty_cache()
        
        print("⏳ 正在載入 多語言文本向量化模型...")
        '''
        - 概念：這是專門用來做「語意嵌入（Embedding）」的類別。

        - 細節：人類的文字（例如「貓咪」和「小喵」）對電腦來說是
        完全不同的字串。這個物件的作用是將文字丟進去，它會輸出一個
        包含 384 個浮點數的陣列（向量）。在那個高維度的數學空間中，
        「貓咪」和「小喵」算出來的數字會極度接近。這就是 AI 能夠
        理解「換句話說」的秘密。
        '''
        # 建立文字向量化模型（多語言版，輸出 384 維向量）
        self.embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            device=self.device
        )
        print("✅ 所有 PyTorch 模型載入完畢，準備就緒！\n")

    # === 方法 1：語音轉文字 ===
    def transcribe_audio(self, file_path: str) -> str:
        """將語音檔案轉換為文字"""
        # 先確認檔案存在，避免後續模型呼叫出錯
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"找不到音檔: {file_path}")

        print(f"🎙️ [Whisper] 正在使用 4070 進行語音辨識: {os.path.basename(file_path)}")
        # 呼叫 Whisper 管線，指定辨識語言為中文（zh）
        result = self.stt_pipeline(file_path, generate_kwargs={"language": "zh"})
        return result["text"]

    # === 方法 2：文字向量化 ===
    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """將文字片段轉換為向量陣列"""
        # encode 回傳 numpy 陣列，轉成 Python list 方便後續存入 ChromaDB
        embeddings = self.embedding_model.encode(texts)
        return embeddings.tolist()

# === 建立全域單例 ===
# 模組被匯入時就立刻初始化並載入模型，全專案共用同一個引擎實例（避免重複載入模型佔顯存）
ai_engine = AIEngine()