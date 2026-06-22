"""图片解析器实现 - 结合OCR与VLM"""
from pathlib import Path
from typing import List, Dict, Any, Optional
from app.core.factory import Factory, BaseParser


@Factory.register_parser("image")
class ImageParser(BaseParser):
    """图片文档解析器"""

    def __init__(self, ocr_enabled: bool = True, vlm_enabled: bool = False):
        self.ocr_enabled = ocr_enabled
        self.vlm_enabled = vlm_enabled

    def parse(self, file_path: str) -> List[Dict]:
        """解析图片文档"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "rb") as f:
            image_bytes = f.read()

        doc_metadata = {
            "source": str(file_path.name),
            "file_path": str(file_path.absolute()),
            "title": file_path.stem,
            "author": "",
            "creation_date": "",
            "modified_date": "",
        }

        chunks = []
        
        if self.ocr_enabled:
            ocr_text = self._ocr_image(image_bytes)
            if ocr_text:
                chunks.append({
                    "content": ocr_text,
                    "content_type": "text",
                    "chunk_type": "ocr",
                    "position": "ocr_0",
                    **doc_metadata,
                })

        if self.vlm_enabled:
            vlm_text = self._vlm_analyze(image_bytes, str(file_path))
            if vlm_text:
                chunks.append({
                    "content": vlm_text,
                    "content_type": "text",
                    "chunk_type": "vlm",
                    "position": "vlm_0",
                    **doc_metadata,
                })

        return chunks

    def _ocr_image(self, image_bytes: bytes) -> str:
        """OCR识别图片中的文本"""
        try:
            from rapidocr_llama import RapidOCR
            ocr = RapidOCR()
            result, _ = ocr(image_bytes)
            if result:
                return "\n".join([line[1] for line in result])
        except Exception as e:
            return f"[OCR failed: {str(e)}]"
        return ""

    def _vlm_analyze(self, image_bytes: bytes, file_path: str) -> str:
        """使用VLM分析图片内容"""
        try:
            import ollama
            response = ollama.chat(
                model="qwen3.5:9b",
                messages=[
                    {
                        "role": "user",
                        "content": "请详细描述这张图片的内容，包括文字、图表、图像元素等：",
                        "images": [file_path]
                    }
                ]
            )
            return response["message"]["content"]
        except Exception as e:
            return f"[VLM analysis failed: {str(e)}]"
        return ""
