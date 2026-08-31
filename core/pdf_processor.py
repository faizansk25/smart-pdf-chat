"""PDF Processor — Extract and chunk PDF content."""

from typing import List, Dict, Any, Tuple
import tempfile
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader


class PDFProcessor:
    """Process PDFs into chunks for indexing."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def process_pdf(self, uploaded_file) -> Tuple[List[Dict], List[Dict]]:
        """Process a PDF into chunks and page contents."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            loader = PyPDFLoader(tmp_path)
            pages = loader.load()

            page_contents = [
                {"page": i + 1, "content": p.page_content, "source": uploaded_file.name}
                for i, p in enumerate(pages)
            ]

            chunks = self.splitter.split_documents(pages)
            formatted = [
                {
                    "content": c.page_content,
                    "metadata": {
                        "page": c.metadata.get("page", 0) + 1,
                        "source": uploaded_file.name,
                    },
                }
                for c in chunks
            ]

            return formatted, page_contents
        finally:
            os.unlink(tmp_path)
