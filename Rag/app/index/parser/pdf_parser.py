"""PDF解析器实现"""
import fitz
import pdfplumber
from pathlib import Path
from typing import List, Dict, Any, Optional
from app.core.factory import Factory, BaseParser
from app.core.config import get_config


@Factory.register_parser("pdf")
class PDFParser(BaseParser):
    """PDF文档解析器"""

    def __init__(self, extract_images: bool = True, ocr_enabled: bool = False):
        self.extract_images = extract_images
        self.ocr_enabled = ocr_enabled
        self.config = get_config()

    def parse(self, file_path: str) -> List[Dict]:
        """解析PDF文档"""
        chunks = []
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        doc_metadata = self._extract_metadata(file_path)
        
        try:
            text_chunks = self._extract_text_chunks(file_path)
            chunks.extend(text_chunks)
            
            if self.extract_images:
                image_chunks = self._extract_image_chunks(file_path)
                chunks.extend(image_chunks)
                
        except Exception as e:
            raise RuntimeError(f"Failed to parse PDF: {str(e)}")

        for chunk in chunks:
            chunk.update(doc_metadata)

        return chunks

    def _extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        """提取文档元数据"""
        try:
            with fitz.open(file_path) as doc:
                metadata = doc.metadata
                return {
                    "source": str(file_path.name),
                    "file_path": str(file_path.absolute()),
                    "page_count": len(doc),
                    "title": metadata.get("title", file_path.stem),
                    "author": metadata.get("author", ""),
                    "creation_date": metadata.get("creationDate", ""),
                    "modified_date": metadata.get("modDate", ""),
                }
        except:
            return {
                "source": str(file_path.name),
                "file_path": str(file_path.absolute()),
                "page_count": 0,
                "title": file_path.stem,
                "author": "",
                "creation_date": "",
                "modified_date": "",
            }

    def _extract_text_chunks(self, file_path: Path) -> List[Dict]:
        """提取文本内容"""
        chunks = []
        
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                text = page.extract_text()
                
                if text and text.strip():
                    chunks.append({
                        "content": text.strip(),
                        "page": page_num,
                        "content_type": "text",
                        "chunk_type": "page",
                        "position": f"page_{page_num}",
                    })

        return chunks

    def _extract_image_chunks(self, file_path: Path) -> List[Dict]:
        """提取图片内容（配合OCR）"""
        chunks = []
        
        with fitz.open(file_path) as doc:
            for page_num, page in enumerate(doc, 1):
                image_list = page.get_images(full=True)
                
                for img_index, img_info in enumerate(image_list):
                    xref = img_info[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    
                    image_content = self._process_image(image_bytes, image_ext)
                    
                    if image_content:
                        chunks.append({
                            "content": image_content,
                            "page": page_num,
                            "content_type": "image",
                            "chunk_type": "image",
                            "position": f"page_{page_num}_image_{img_index}",
                            "image_ext": image_ext,
                        })

        return chunks

    def _process_image(self, image_bytes: bytes, image_ext: str) -> Optional[str]:
        """处理图片，提取文本信息"""
        if self.ocr_enabled:
            return self._ocr_image(image_bytes)
        return ""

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
