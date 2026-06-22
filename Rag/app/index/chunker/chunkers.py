"""分块器实现"""
from typing import List, Dict, Any
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter, TokenTextSplitter
from app.core.factory import Factory, BaseChunker
from app.core.config import get_config


@Factory.register_chunker("recursive")
class RecursiveChunker(BaseChunker):
    """基于递归字符分割的分块器"""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""],
        )

    def chunk(self, text: str, metadata: Dict | None = None) -> List[Dict]:
        """分块文本"""
        if not text or not text.strip():
            return []

        chunks = self.splitter.split_text(text)
        result = []
        
        for i, chunk in enumerate(chunks):
            chunk_info = {
                "content": chunk.strip(),
                "chunk_index": i,
                "total_chunks": len(chunks),
                "chunk_type": "recursive",
            }
            if metadata:
                chunk_info.update(metadata)
            result.append(chunk_info)
        
        return result


@Factory.register_chunker("token")
class TokenChunker(BaseChunker):
    """基于Token的分块器"""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk(self, text: str, metadata: Dict | None = None) -> List[Dict]:
        """分块文本"""
        if not text or not text.strip():
            return []

        chunks = self.splitter.split_text(text)
        result = []
        
        for i, chunk in enumerate(chunks):
            chunk_info = {
                "content": chunk.strip(),
                "chunk_index": i,
                "total_chunks": len(chunks),
                "chunk_type": "token",
            }
            if metadata:
                chunk_info.update(metadata)
            result.append(chunk_info)
        
        return result


@Factory.register_chunker("semantic")
class SemanticChunker(BaseChunker):
    """基于语义相似度的分块器"""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128, similarity_threshold: float = 0.7):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.similarity_threshold = similarity_threshold

    def chunk(self, text: str, metadata: Dict | None = None) -> List[Dict]:
        """基于语义分块文本"""
        if not text or not text.strip():
            return []

        sentences = self._split_into_sentences(text)
        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunks.append("\n".join(current_chunk))
                overlap = current_chunk[-1] if len(current_chunk) > 1 else ""
                current_chunk = [overlap, sentence]
                current_length = len("\n".join(current_chunk))
            else:
                current_chunk.append(sentence)
                current_length += sentence_length

        if current_chunk:
            chunks.append("\n".join(current_chunk))

        result = []
        for i, chunk in enumerate(chunks):
            chunk_info = {
                "content": chunk.strip(),
                "chunk_index": i,
                "total_chunks": len(chunks),
                "chunk_type": "semantic",
            }
            if metadata:
                chunk_info.update(metadata)
            result.append(chunk_info)
        
        return result

    def _split_into_sentences(self, text: str) -> List[str]:
        """将文本分割为句子"""
        import re
        sentences = re.split(r'(?<=[。！？；])', text)
        return [s.strip() for s in sentences if s.strip()]
