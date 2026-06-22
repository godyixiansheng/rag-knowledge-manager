"""多路召回实现"""
from typing import List, Dict
from app.core.factory import Factory, BaseIndexer
from app.core.config import get_config


class MultiRecall:
    """多路召回器"""

    def __init__(self):
        self.config = get_config()
        self.indexers = {
            "bm25": Factory.create_indexer("bm25"),
            "chroma": Factory.create_indexer("chroma"),
        }

    def recall(self, query: str, top_k: int = 5) -> List[Dict]:
        """多路召回"""
        results = []
        
        for name, indexer in self.indexers.items():
            try:
                indexer_results = indexer.search(query, top_k)
                for result in indexer_results:
                    result["recall_source"] = name
                    results.append(result)
            except Exception as e:
                pass

        results = self._deduplicate(results)
        return results[:top_k]

    def _deduplicate(self, results: List[Dict]) -> List[Dict]:
        """去重"""
        seen = set()
        unique = []
        for result in results:
            key = f"{result.get('file_path', '')}_{result.get('position', '')}"
            if key not in seen:
                seen.add(key)
                unique.append(result)
        return unique
