"""增量索引模块"""
import hashlib
import json
from pathlib import Path
from typing import Any
from datetime import datetime


class DocumentHash:
    """文档 Hash 信息"""

    def __init__(self, doc_id: str, file_path: str, file_hash: str, modified_time: float):
        self.doc_id = doc_id
        self.file_path = file_path
        self.file_hash = file_hash
        self.modified_time = modified_time


class IncrementalIndexer:
    """增量索引管理器"""

    def __init__(self, hash_db_path: str = "data/hash_db.json"):
        self.hash_db_path = Path(hash_db_path)
        self.hash_db: dict[str, dict] = {}
        self._load_hash_db()

    def _load_hash_db(self):
        """加载 hash 数据库"""
        if self.hash_db_path.exists():
            with open(self.hash_db_path, "r", encoding="utf-8") as f:
                self.hash_db = json.load(f)

    def _save_hash_db(self):
        """保存 hash 数据库"""
        self.hash_db_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.hash_db_path, "w", encoding="utf-8") as f:
            json.dump(self.hash_db, f, ensure_ascii=False, indent=2)

    def compute_file_hash(self, file_path: str) -> str:
        """计算文件 hash"""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def add_document(self, file_path: str) -> DocumentHash:
        """添加文档，返回 hash 信息"""
        path = Path(file_path)
        doc_id = hashlib.md5(str(path.absolute()).encode()).hexdigest()
        file_hash = self.compute_file_hash(file_path)
        modified_time = path.stat().st_mtime

        doc_hash = DocumentHash(
            doc_id=doc_id,
            file_path=str(path.absolute()),
            file_hash=file_hash,
            modified_time=modified_time
        )

        self.hash_db[doc_id] = {
            "doc_id": doc_id,
            "file_path": str(path.absolute()),
            "file_hash": file_hash,
            "modified_time": modified_time,
            "indexed_at": datetime.now().isoformat()
        }
        self._save_hash_db()
        return doc_hash

    def is_changed(self, file_path: str) -> bool:
        """检查文档是否已修改"""
        path = Path(file_path)
        if not path.exists():
            return False

        doc_id = hashlib.md5(str(path.absolute()).encode()).hexdigest()
        if doc_id not in self.hash_db:
            return True

        current_hash = self.compute_file_hash(file_path)
        return current_hash != self.hash_db[doc_id]["file_hash"]

    def is_deleted(self, file_path: str) -> bool:
        """检查文档是否已删除"""
        path = Path(file_path)
        return not path.exists()

    def remove_document(self, file_path: str):
        """从 hash 数据库移除文档"""
        path = Path(file_path)
        doc_id = hashlib.md5(str(path.absolute()).encode()).hexdigest()
        if doc_id in self.hash_db:
            del self.hash_db[doc_id]
            self._save_hash_db()

    def get_all_doc_ids(self) -> list[str]:
        """获取所有已索引的文档 ID"""
        return list(self.hash_db.keys())

    def sync_with_directory(self, directory: str) -> dict[str, list[str]]:
        """同步目录，返回新增、修改、删除的文档列表"""
        directory = Path(directory)
        changed = {"added": [], "modified": [], "deleted": []}

        existing_paths = set()
        for file_path in directory.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in [".pdf", ".md", ".txt", ".png", ".jpg", ".jpeg"]:
                existing_paths.add(str(file_path.absolute()))

                if self.is_changed(str(file_path)):
                    if str(file_path.absolute()) in [v["file_path"] for v in self.hash_db.values()]:
                        changed["modified"].append(str(file_path))
                    else:
                        changed["added"].append(str(file_path))

        for doc_id, info in list(self.hash_db.items()):
            if info["file_path"] not in existing_paths:
                changed["deleted"].append(info["file_path"])
                self.remove_document(info["file_path"])

        return changed
