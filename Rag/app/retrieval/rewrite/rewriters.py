"""查询改写器实现"""
from typing import List
from app.core.factory import Factory, BaseQueryRewriter
from app.core.config import get_config
from app.core.cache import get_cache


@Factory.register_rewriter("hyde")
class HyDERewriter(BaseQueryRewriter):
    """基于HyDE的查询改写器"""

    def __init__(self):
        self.config = get_config()
        self.cache = get_cache()

    @staticmethod
    def _generate_hypothetical_answer(query: str) -> str:
        """生成假设性回答"""
        import ollama
        
        prompt = f"""
基于以下问题，生成一个详细的假设性回答。这个回答应该涵盖问题可能涉及的各个方面，
但不需要是真实的或基于实际知识。

问题：{query}

假设性回答：
"""
        
        response = ollama.chat(
            model="qwen3.5:9b",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        return response["message"]["content"]

    def rewrite(self, query: str) -> str:
        """改写查询 - 生成HyDE假设性回答"""
        if not self.config.retrieval.enable_hyde:
            return query

        cached = self.cache.llm_response_cache.get(f"hyde_{query}")
        if cached:
            return cached

        hypothetical = self._generate_hypothetical_answer(query)
        rewritten = f"{query}\n\n假设性回答：{hypothetical}"
        
        self.cache.llm_response_cache.set(f"hyde_{query}", rewritten)
        return rewritten


@Factory.register_rewriter("expansion")
class QueryExpansionRewriter(BaseQueryRewriter):
    """查询扩展改写器"""

    def __init__(self):
        self.config = get_config()

    def rewrite(self, query: str) -> str:
        """扩展查询，生成多个相关查询"""
        import ollama
        
        prompt = f"""
对于以下问题，请生成3-5个相关的子问题或扩展查询，帮助更好地检索相关信息。

问题：{query}

扩展查询：
"""
        
        response = ollama.chat(
            model="qwen3.5:9b",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        expanded = response["message"]["content"]
        return f"{query}\n\n{expanded}"


@Factory.register_rewriter("decomposition")
class QueryDecompositionRewriter(BaseQueryRewriter):
    """查询分解改写器"""

    def rewrite(self, query: str) -> str:
        """分解复杂查询为多个子查询"""
        import ollama
        
        prompt = f"""
请将以下复杂问题分解为多个简单的子问题：

问题：{query}

子问题列表：
"""
        
        response = ollama.chat(
            model="qwen3.5:9b",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        decomposed = response["message"]["content"]
        return f"{query}\n\n子问题：{decomposed}"
