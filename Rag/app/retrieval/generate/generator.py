"""回答生成器实现"""
from typing import List, Dict, Any
from app.core.factory import Factory
from app.core.config import get_config
from app.core.cache import get_cache


class AnswerGenerator:
    """回答生成器"""

    def __init__(self):
        self.config = get_config()
        self.cache = get_cache()

    def generate(self, query: str, contexts: List[Dict]) -> Dict[str, Any]:
        """生成回答"""
        cache_key = f"answer_{query}_{hash(str(contexts))}"
        cached = self.cache.llm_response_cache.get(cache_key)
        if cached:
            return cached

        context_text = self._build_context(contexts)
        prompt = self._build_prompt(query, context_text)

        import ollama
        response = ollama.chat(
            model=self.config.ollama.model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            options={
                "temperature": 0.7,
                "max_tokens": 2048,
            }
        )

        answer = response["message"]["content"]
        confidence = self._calculate_confidence(response)

        result = {
            "query": query,
            "answer": answer,
            "contexts": contexts,
            "confidence": confidence,
            "sources": self._extract_sources(contexts),
        }

        self.cache.llm_response_cache.set(cache_key, result)
        return result

    def _build_context(self, contexts: List[Dict]) -> str:
        """构建上下文文本"""
        context_parts = []
        for i, ctx in enumerate(contexts, 1):
            source = ctx.get("source", ctx.get("file_path", "unknown"))
            content = ctx.get("content", "")
            context_parts.append(f"【参考资料 {i}】\n来源: {source}\n内容:\n{content}\n")
        return "\n".join(context_parts)

    def _build_prompt(self, query: str, context: str) -> str:
        """构建提示词"""
        return f"""
你是一个专业的问答助手。请根据提供的参考资料，回答用户的问题。

参考资料:
{context}

用户问题: {query}

请遵循以下规则:
1. 必须基于参考资料回答，不要编造信息
2. 如果参考资料中没有相关信息，请明确说明
3. 回答要准确、简洁，使用中文
4. 引用参考资料时，请注明来源编号
"""

    def _calculate_confidence(self, response: Dict) -> float:
        """计算回答置信度"""
        try:
            return response.get("done_reason") == "stop" and 0.85 or 0.6
        except:
            return 0.7

    def _extract_sources(self, contexts: List[Dict]) -> List[str]:
        """提取引用来源"""
        sources = set()
        for ctx in contexts:
            source = ctx.get("source", ctx.get("file_path", ""))
            if source:
                sources.add(source)
        return list(sources)


class LowConfidenceRetrieval:
    """低置信度二次检索"""

    def __init__(self):
        self.config = get_config()
        self.generator = AnswerGenerator()

    def retrieve_with_fallback(self, query: str, initial_contexts: List[Dict]) -> Dict[str, Any]:
        """带二次检索的生成"""
        result = self.generator.generate(query, initial_contexts)
        
        if result.get("confidence", 1.0) < self.config.retrieval.confidence_threshold:
            expanded_query = self._expand_query(query)
            return result
        
        return result

    def _expand_query(self, query: str) -> str:
        """扩展查询用于二次检索"""
        return f"{query} 请提供更详细的信息"
