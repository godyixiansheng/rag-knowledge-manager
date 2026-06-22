"""配置管理模块"""
import yaml
from pathlib import Path
from typing import Any
from pydantic import BaseModel


class OllamaConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    model: str = "qwen3.5:9b"
    timeout: int = 120


class EmbeddingConfig(BaseModel):
    model: str = "bge-m3"
    device: str = "cuda"
    batch_size: int = 32


class RerankConfig(BaseModel):
    model: str = "bge-reranker-v2-m3"
    device: str = "cuda"
    top_k: int = 10


class IndexConfig(BaseModel):
    chunk_size: int = 512
    chunk_overlap: int = 128
    bm25_index_name: str = "bm25_index"
    vector_index_name: str = "vector_index"


class RetrievalConfig(BaseModel):
    top_k: int = 5
    rerank_top_k: int = 3
    confidence_threshold: float = 0.5
    enable_hyde: bool = True


class PDFConfig(BaseModel):
    extract_images: bool = True
    ocr_enabled: bool = True
    ocr_lang: str = "ch+eng"


class CacheConfig(BaseModel):
    enabled: bool = True
    llm_response_ttl: int = 3600
    index_ttl: int = 86400


class ProjectConfig(BaseModel):
    name: str = "RAG-Knowledge-Manager"
    version: str = "0.1.0"
    data_dir: str = "data"


class Config(BaseModel):
    project: ProjectConfig = ProjectConfig()
    ollama: OllamaConfig = OllamaConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    rerank: RerankConfig = RerankConfig()
    index: IndexConfig = IndexConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    pdf: PDFConfig = PDFConfig()
    cache: CacheConfig = CacheConfig()


_config: Config | None = None


def load_config(config_path: str = "config.yaml") -> Config:
    """加载配置文件"""
    global _config
    if _config is None:
        path = Path(config_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                _config = Config(**data)
        else:
            _config = Config()
    return _config


def get_config() -> Config:
    """获取配置单例"""
    return load_config()
