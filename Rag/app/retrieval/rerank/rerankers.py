"""Rerank 重排器实现"""
from typing import List, Dict
from app.core.factory import Factory, BaseReranker
from app.core.config import get_config


@Factory.register_reranker("simple")
class SimpleReranker(BaseReranker):
    """简单的基于TF-IDF相似度的重排器"""

    def __init__(self):
        pass

    def _compute_similarity(self, query: str, text: str) -> float:
        """计算简单的文本相似度"""
        query_words = set(query.lower().split())
        text_words = set(text.lower().split())
        if not query_words or not text_words:
            return 0.0
        return len(query_words & text_words) / len(query_words | text_words)

    def rerank(self, query: str, candidates: List[Dict], top_k: int = 3) -> List[Dict]:
        """重排候选结果"""
        if not candidates:
            return []

        results = []
        for candidate in candidates:
            content = candidate.get("content", "")
            similarity = self._compute_similarity(query, content)
            results.append({
                **candidate,
                "rerank_score": similarity,
            })

        results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        return results[:top_k]


@Factory.register_reranker("bge")
class BGEReranker(BaseReranker):
    """基于BGE-Reranker的重排器"""

    def __init__(self, model_name: str = "bge-reranker-v2-m3", device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载模型"""
        try:
            from FlagEmbedding import FlagReranker
            self.model = FlagReranker(
                self.model_name,
                use_fp16=True,
                device=self.device,
            )
        except Exception:
            self.model = None

    def rerank(self, query: str, candidates: List[Dict], top_k: int = 3) -> List[Dict]:
        """重排候选结果"""
        if not self.model:
            self._load_model()
            if not self.model:
                simple_reranker = Factory.create_reranker("simple")
                return simple_reranker.rerank(query, candidates, top_k)

        if not candidates:
            return []

        pairs = [[query, candidate.get("content", "")] for candidate in candidates]
        scores = self.model.compute_score(pairs)

        results = []
        for i, candidate in enumerate(candidates):
            results.append({
                **candidate,
                "rerank_score": float(scores[i]),
            })

        results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        return results[:top_k]


@Factory.register_reranker("cross")
class CrossEncoderReranker(BaseReranker):
    """基于Cross-Encoder的重排器"""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载模型"""
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(
            self.model_name,
            device=self.device,
        )

    def rerank(self, query: str, candidates: List[Dict], top_k: int = 3) -> List[Dict]:
        """重排候选结果"""
        if not self.model:
            self._load_model()

        if not candidates:
            return []

        pairs = [[query, candidate.get("content", "")] for candidate in candidates]
        scores = self.model.predict(pairs)

        results = []
        for i, candidate in enumerate(candidates):
            results.append({
                **candidate,
                "rerank_score": float(scores[i]),
            })

        results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        return results[:top_k]
