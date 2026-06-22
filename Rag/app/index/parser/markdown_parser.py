"""Markdown解析器实现"""
import markdown
from pathlib import Path
from typing import List, Dict, Any
from app.core.factory import Factory, BaseParser


@Factory.register_parser("markdown")
class MarkdownParser(BaseParser):
    """Markdown文档解析器"""

    def __init__(self):
        pass

    def parse(self, file_path: str) -> List[Dict]:
        """解析Markdown文档"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        doc_metadata = {
            "source": str(file_path.name),
            "file_path": str(file_path.absolute()),
            "title": file_path.stem,
            "author": "",
            "creation_date": "",
            "modified_date": "",
        }

        chunks = self._parse_markdown(content)
        
        for chunk in chunks:
            chunk.update(doc_metadata)

        return chunks

    def _parse_markdown(self, content: str) -> List[Dict]:
        """解析Markdown内容，提取结构化信息"""
        chunks = []
        lines = content.split("\n")
        
        current_section = ""
        current_content = []
        section_level = 0
        position = 0

        for line in lines:
            if line.startswith("#"):
                if current_content:
                    chunks.append({
                        "content": "\n".join(current_content).strip(),
                        "section": current_section,
                        "section_level": section_level,
                        "content_type": "text",
                        "chunk_type": "section",
                        "position": f"section_{position}",
                    })
                    position += 1
                
                section_level = line.count("#")
                current_section = line.lstrip("#").strip()
                current_content = []
            else:
                current_content.append(line)

        if current_content:
            chunks.append({
                "content": "\n".join(current_content).strip(),
                "section": current_section,
                "section_level": section_level,
                "content_type": "text",
                "chunk_type": "section",
                "position": f"section_{position}",
            })

        return chunks
