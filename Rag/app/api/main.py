"""FastAPI 接口实现"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
from pathlib import Path
import shutil
import uuid

from app.core.config import get_config
from app.core.factory import Factory
from app.core.incremental import IncrementalIndexer
from app.retrieval.rewrite import HyDERewriter
from app.retrieval.recall import MultiRecall
from app.retrieval.rerank import BGEReranker
from app.retrieval.generate import AnswerGenerator

app = FastAPI(title="RAG Knowledge Manager API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

config = get_config()

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    query: str
    answer: str
    confidence: float
    sources: List[str]
    contexts: List[Dict[str, Any]]

class IndexResponse(BaseModel):
    success: bool
    message: str
    doc_ids: List[str]

@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """问答接口"""
    try:
        rewriter = HyDERewriter()
        rewritten_query = rewriter.rewrite(request.query)
        
        recall = MultiRecall()
        candidates = recall.recall(rewritten_query, top_k=config.retrieval.top_k)
        
        reranker = Factory.create_reranker("simple")
        reranked = reranker.rerank(request.query, candidates, top_k=config.retrieval.rerank_top_k)
        
        generator = AnswerGenerator()
        result = generator.generate(request.query, reranked)
        
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/index/upload", response_model=IndexResponse)
async def upload_and_index(files: List[UploadFile] = File(...)):
    """上传并索引文档"""
    try:
        doc_ids = []
        incremental = IncrementalIndexer()
        
        for file in files:
            file_path = Path(config.project.data_dir) / "documents" / file.filename
            with open(file_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            
            doc_hash = incremental.add_document(str(file_path))
            doc_ids.append(doc_hash.doc_id)
            
            parser = _get_parser(file.filename)
            chunks = parser.parse(str(file_path))
            
            chunker = Factory.create_chunker("recursive", 
                                            chunk_size=config.index.chunk_size, 
                                            chunk_overlap=config.index.chunk_overlap)
            
            all_chunks = []
            for chunk in chunks:
                if chunk.get("content"):
                    all_chunks.extend(chunker.chunk(chunk["content"], chunk))
            
            vectorizer = Factory.create_vectorizer("simple")
            contents = [c["content"] for c in all_chunks]
            vectors = vectorizer.embed(contents)
            
            indexer = Factory.create_indexer("hybrid")
            indexer.add(all_chunks, vectors)
        
        return IndexResponse(success=True, message="Index completed", doc_ids=doc_ids)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/index/{doc_id}", response_model=IndexResponse)
async def delete_document(doc_id: str):
    """删除索引文档"""
    try:
        incremental = IncrementalIndexer()
        doc_ids = incremental.get_all_doc_ids()
        
        if doc_id not in doc_ids:
            raise HTTPException(status_code=404, detail="Document not found")
        
        for info in incremental.hash_db.values():
            if info["doc_id"] == doc_id:
                file_path = info["file_path"]
                incremental.remove_document(file_path)
                if Path(file_path).exists():
                    Path(file_path).unlink()
                break
        
        return IndexResponse(success=True, message="Document deleted", doc_ids=[doc_id])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/index/list")
async def list_documents():
    """列出已索引文档"""
    incremental = IncrementalIndexer()
    return {"documents": list(incremental.hash_db.values())}

@app.post("/api/index/sync")
async def sync_documents():
    """同步目录中的文档"""
    try:
        incremental = IncrementalIndexer()
        directory = Path(config.project.data_dir) / "documents"
        changes = incremental.sync_with_directory(str(directory))
        
        for file_path in changes["added"] + changes["modified"]:
            parser = _get_parser(file_path)
            chunks = parser.parse(file_path)
            
            chunker = Factory.create_chunker("recursive",
                                            chunk_size=config.index.chunk_size,
                                            chunk_overlap=config.index.chunk_overlap)
            
            all_chunks = []
            for chunk in chunks:
                if chunk.get("content"):
                    all_chunks.extend(chunker.chunk(chunk["content"], chunk))
            
            vectorizer = Factory.create_vectorizer("simple")
            contents = [c["content"] for c in all_chunks]
            vectors = vectorizer.embed(contents)
            
            indexer = Factory.create_indexer("hybrid")
            indexer.add(all_chunks, vectors)
            
            incremental.add_document(file_path)
        
        return {"success": True, "changes": changes}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def _get_parser(filename: str):
    """根据文件名获取解析器"""
    ext = Path(filename).suffix.lower()
    if ext in [".pdf"]:
        return Factory.create_parser("pdf")
    elif ext in [".md", ".markdown"]:
        return Factory.create_parser("markdown")
    elif ext in [".png", ".jpg", ".jpeg"]:
        return Factory.create_parser("image")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
