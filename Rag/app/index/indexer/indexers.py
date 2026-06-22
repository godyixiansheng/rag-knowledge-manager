"""索引器实现 - 双索引（BM25 + Chroma）"""
import uuid
from typing import List, Dict, Any
import chromadb
from rank_bm25 import BM25Okapi
from app.core.factory import Factory, BaseIndexer
from app.core.config import get_config


@Factory.register_indexer("bm25")
class BM25Indexer(BaseIndexer):
    """BM25索引器"""

    def __init__(self, index_path: str = "data/index/bm25"):
        self.index_path = index_path
        self.bm25 = None
        self.corpus = []
        self.metadata = []
        self.initialized = False

    def add(self, chunks: List[Dict], vectors: List[List[float]] = None):
        """添加文档到索引"""
        for chunk in chunks:
            content = chunk.get("content", "")
            if content:
                self.corpus.append(content)
                self.metadata.append(chunk)
        
        if self.corpus:
            tokenized_corpus = [doc.split(" ") for doc in self.corpus]
            self.bm25 = BM25Okapi(tokenized_corpus)
            self.initialized = True

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """搜索索引"""
        if not self.initialized or not self.bm25:
            return []

        tokenized_query = query.split(" ")
        scores = self.bm25.get_scores(tokenized_query)
        
        results = []
        for idx in scores.argsort()[-top_k:][::-1]:
            if scores[idx] > 0:
                results.append({
                    **self.metadata[idx],
                    "score": float(scores[idx]),
                    "rank": len(results) + 1,
                    "source": "bm25",
                })
        
        return results


@Factory.register_indexer("chroma")
class ChromaIndexer(BaseIndexer):
    """Chroma向量索引器"""

    def __init__(self, index_path: str = "data/index/chroma"):
        self.index_path = index_path
        self.client = chromadb.PersistentClient(path=index_path)
        self.collection = self.client.get_or_create_collection("rag_knowledge")

    def add(self, chunks: List[Dict], vectors: List[List[float]]):
        """添加文档到索引"""
        if not chunks or not vectors:
            return

        ids = [str(uuid.uuid4()) for _ in chunks]
        documents = [chunk.get("content", "") for chunk in chunks]
        metadatas = [{k: v for k, v in chunk.items() if k != "content"} for chunk in chunks]

        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=vectors,
        )

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """搜索索引"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
            )

            if results and results["documents"]:
                matched = []
                for i in range(len(results["documents"][0])):
                    matched.append({
                        "content": results["documents"][0][i],
                        **(results["metadatas"][0][i] if results["metadatas"] else {}),
                        "score": float(results["distances"][0][i]),
                        "rank": i + 1,
                        "source": "chroma",
                    })
                return matched
        except Exception as e:
            pass
        return []


@Factory.register_indexer("hybrid")
class HybridIndexer(BaseIndexer):
    """混合索引器（BM25 + Chroma）"""

    def __init__(self):
        self.bm25_indexer = BM25Indexer()
        self.chroma_indexer = ChromaIndexer()
        self.config = get_config()

    def add(self, chunks: List[Dict], vectors: List[List[float]]):
        """添加文档到索引"""
        self.bm25_indexer.add(chunks, vectors)
        self.chroma_indexer.add(chunks, vectors)

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """混合搜索"""
        bm25_results = self.bm25_indexer.search(query, top_k)
        chroma_results = self.chroma_indexer.search(query, top_k)

        merged = {}
        for result in bm25_results + chroma_results:
            key = f"{result.get('file_path', '')}_{result.get('position', '')}"
            if key not in merged:
                merged[key] = result
            else:
                merged[key]["score"] = (merged[key].get("score", 0) + result.get("score", 0)) / 2

        sorted_results = sorted(merged.values(), key=lambda x: x.get("score", 0), reverse=True)
        return sorted_results[:top_k]
