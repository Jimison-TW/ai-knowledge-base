# ai_engine.py
import torch
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import os
import gc  # 導入垃圾回收模組

class AIEngine:
    def __init__(self):
        # 🔗 強制驅動你的 NVIDIA RTX 4070
        if torch.cuda.is_available():
            self.device = "cuda"
            # 🧹 強制回收 Python 垃圾物件
            gc.collect()
            # 🧹 清空 PyTorch 快取
            torch.cuda.empty_cache()
            # ⚙️ 優化記憶體分配，防止 Windows 上的虛假 OOM
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            torch.cuda.set_per_process_memory_fraction(1.0, 0) # 允許使用全部顯存
        else:
            self.device = "cpu"
            
        print(f"\n🔥 [AI Engine] 初始化成功！已成功驅動顯示卡: 【{torch.cuda.get_device_name(0).upper()}】")
        
        # 4070 支援 float16（半精度），運算速度會翻倍且極省顯存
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
        self.embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            device=self.device
        )
        print("✅ 所有 PyTorch 模型載入完畢，準備就緒！\n")

    def transcribe_audio(self, file_path: str) -> str:
        """將語音檔案轉換為文字"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"找不到音檔: {file_path}")
            
        print(f"🎙️ [Whisper] 正在使用 4070 進行語音辨識: {os.path.basename(file_path)}")
        result = self.stt_pipeline(file_path, generate_kwargs={"language": "zh"})
        return result["text"]

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """將文字片段轉換為向量陣列"""
        embeddings = self.embedding_model.encode(texts)
        return embeddings.tolist()

ai_engine = AIEngine()