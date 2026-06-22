"""向量化器实现"""
from typing import List
from app.core.factory import Factory, BaseVectorizer
from app.core.config import get_config


@Factory.register_vectorizer("simple")
class SimpleVectorizer(BaseVectorizer):
    """基于sentence-transformers的轻量级向量化器"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载模型"""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
        except Exception:
            self.model = None

    def embed(self, texts: List[str]) -> List[List[float]]:
        """文本向量化"""
        if not self.model:
            self._load_model()
            if not self.model:
                return self._fallback_embed(texts)
        return self.model.encode(texts).tolist()

    def _fallback_embed(self, texts: List[str]) -> List[List[float]]:
        """简单的字符级向量化作为后备方案"""
        embeddings = []
        for text in texts:
            embedding = [ord(c) / 1000 for c in text[:512]]
            if len(embedding) < 384:
                embedding.extend([0.0] * (384 - len(embedding)))
            embeddings.append(embedding[:384])
        return embeddings


@Factory.register_vectorizer("ollama")
class OllamaVectorizer(BaseVectorizer):
    """基于Ollama的向量化器"""

    def __init__(self, model_name: str = "qwen3.5:9b"):
        self.model_name = model_name

    def embed(self, texts: List[str]) -> List[List[float]]:
        """文本向量化"""
        import ollama
        embeddings = []
        for text in texts:
            response = ollama.embeddings(model=self.model_name, prompt=text)
            embeddings.append(response["embedding"])
        return embeddings


@Factory.register_vectorizer("bge")
class BGEVectorizer(BaseVectorizer):
    """基于BGE模型的向量化器"""

    def __init__(self, model_name: str = "bge-m3", device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载模型"""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
        except Exception:
            self.model = None

    def embed(self, texts: List[str]) -> List[List[float]]:
        """文本向量化"""
        if not self.model:
            self._load_model()
            if not self.model:
                ollama_vec = OllamaVectorizer()
                return ollama_vec.embed(texts)
        return self.model.encode(texts).tolist()


@Factory.register_vectorizer("flag")
class FlagEmbeddingVectorizer(BaseVectorizer):
    """基于FlagEmbedding的向量化器"""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载模型"""
        try:
            from FlagEmbedding import FlagModel
            self.model = FlagModel(
                self.model_name,
                query_instruction_for_retrieval="为这个句子生成表示以用于检索:",
                device=self.device,
            )
        except Exception:
            self.model = None

    def embed(self, texts: List[str]) -> List[List[float]]:
        """文本向量化"""
        if not self.model:
            self._load_model()
            if not self.model:
                ollama_vec = OllamaVectorizer()
                return ollama_vec.embed(texts)
        return self.model.encode(texts).tolist()
