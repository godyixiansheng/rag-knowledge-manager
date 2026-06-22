"""工厂模式模块 - 实现解析器/检索器等可插拔"""
from abc import ABC, abstractmethod
from typing import Any, Type


class BaseParser(ABC):
    """文档解析器基类"""

    @abstractmethod
    def parse(self, file_path: str) -> list[dict]:
        """解析文档，返回 chunks"""
        pass


class BaseChunker(ABC):
    """分块器基类"""

    @abstractmethod
    def chunk(self, text: str, metadata: dict | None = None) -> list[dict]:
        """分块文本"""
        pass


class BaseVectorizer(ABC):
    """向量化器基类"""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """文本向量化"""
        pass


class BaseIndexer(ABC):
    """索引器基类"""

    @abstractmethod
    def add(self, chunks: list[dict], vectors: list[list[float]]):
        """添加文档到索引"""
        pass

    @abstractmethod
    def search(self, query: str, top_k: int) -> list[dict]:
        """搜索索引"""
        pass


class BaseReranker(ABC):
    """重排器基类"""

    @abstractmethod
    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        """重排结果"""
        pass


class BaseQueryRewriter(ABC):
    """查询改写器基类"""

    @abstractmethod
    def rewrite(self, query: str) -> str:
        """改写查询"""
        pass


class Factory:
    """工厂类 - 管理各组件的注册与实例化"""

    _parsers: dict[str, Type[BaseParser]] = {}
    _chunkers: dict[str, Type[BaseChunker]] = {}
    _vectorizers: dict[str, Type[BaseVectorizer]] = {}
    _indexers: dict[str, Type[BaseIndexer]] = {}
    _rerankers: dict[str, Type[BaseReranker]] = {}
    _rewriters: dict[str, Type[BaseQueryRewriter]] = {}

    @classmethod
    def register_parser(cls, name: str):
        """注册解析器"""
        def decorator(cls_: Type[BaseParser]):
            cls._parsers[name] = cls_
            return cls_
        return decorator

    @classmethod
    def register_chunker(cls, name: str):
        """注册分块器"""
        def decorator(cls_: Type[BaseChunker]):
            cls._chunkers[name] = cls_
            return cls_
        return decorator

    @classmethod
    def register_vectorizer(cls, name: str):
        """注册向量化器"""
        def decorator(cls_: Type[BaseVectorizer]):
            cls._vectorizers[name] = cls_
            return cls_
        return decorator

    @classmethod
    def register_indexer(cls, name: str):
        """注册索引器"""
        def decorator(cls_: Type[BaseIndexer]):
            cls._indexers[name] = cls_
            return cls_
        return decorator

    @classmethod
    def register_reranker(cls, name: str):
        """注册重排器"""
        def decorator(cls_: Type[BaseReranker]):
            cls._rerankers[name] = cls_
            return cls_
        return decorator

    @classmethod
    def register_rewriter(cls, name: str):
        """注册查询改写器"""
        def decorator(cls_: Type[BaseQueryRewriter]):
            cls._rewriters[name] = cls_
            return cls_
        return decorator

    @classmethod
    def create_parser(cls, name: str, **kwargs) -> BaseParser:
        """创建解析器实例"""
        if name not in cls._parsers:
            raise ValueError(f"Parser '{name}' not registered")
        return cls._parsers[name](**kwargs)

    @classmethod
    def create_chunker(cls, name: str, **kwargs) -> BaseChunker:
        """创建分块器实例"""
        if name not in cls._chunkers:
            raise ValueError(f"Chunker '{name}' not registered")
        return cls._chunkers[name](**kwargs)

    @classmethod
    def create_vectorizer(cls, name: str, **kwargs) -> BaseVectorizer:
        """创建向量化器实例"""
        if name not in cls._vectorizers:
            raise ValueError(f"Vectorizer '{name}' not registered")
        return cls._vectorizers[name](**kwargs)

    @classmethod
    def create_indexer(cls, name: str, **kwargs) -> BaseIndexer:
        """创建索引器实例"""
        if name not in cls._indexers:
            raise ValueError(f"Indexer '{name}' not registered")
        return cls._indexers[name](**kwargs)

    @classmethod
    def create_reranker(cls, name: str, **kwargs) -> BaseReranker:
        """创建重排器实例"""
        if name not in cls._rerankers:
            raise ValueError(f"Reranker '{name}' not registered")
        return cls._rerankers[name](**kwargs)

    @classmethod
    def create_rewriter(cls, name: str, **kwargs) -> BaseQueryRewriter:
        """创建查询改写器实例"""
        if name not in cls._rewriters:
            raise ValueError(f"QueryRewriter '{name}' not registered")
        return cls._rewriters[name](**kwargs)
