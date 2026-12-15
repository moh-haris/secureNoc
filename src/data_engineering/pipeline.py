import sys
import os

from llama_index.core.schema import TextNode, Document

import logging

logger = logging.getLogger("netrestore")

# Add the project root so the src package can be imported.
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from src.data_engineering.parser import TelecomDocumentParser
from src.data_engineering.chunking import get_pdf_chunker, TelecomMetadataExtractor


def merge_pages_by_file(docs: list) -> list:
    """Merge per-page Documents (as produced by the PDF reader) into one Document per file.

    Without this, a section that crosses a page break is cut in half and the text on
    page 2+ becomes an orphan "Header" chunk that has no section title.
    """
    merged = {}
    order = []
    for doc in docs:
        file_name = doc.metadata.get("file_name", "Unknown")
        if file_name not in merged:
            merged[file_name] = []
            order.append(file_name)
        merged[file_name].append(doc)

    result = []
    for file_name in order:
        pages = merged[file_name]
        metadata = {k: v for k, v in pages[0].metadata.items() if k != "page_label"}
        text = "\n".join(page.get_content() for page in pages)
        result.append(Document(text=text, metadata=metadata))
    return result


class DataPipeline:
    def __init__(self, data_dir: str):
        self.parser = TelecomDocumentParser(data_dir=data_dir)
        self.pdf_chunker = get_pdf_chunker()
        self.metadata_extractor = TelecomMetadataExtractor()

    def run(self, processed_files: set = None) -> list[TextNode]:
        """Load SOP PDFs, split them into chunks, and add metadata."""
        logger.info("Starting data pipeline.")
        docs = self.parser.load_documents(processed_files)
        if not docs:
            logger.info("No new documents to process. Aborting pipeline.")
            return []

        docs = merge_pages_by_file(docs)

        logger.info("Chunking documents.")
        nodes = []
        for doc in docs:
            # Find the vendor in the document text or filename.
            doc_vendor = None
            vendors = ["Cisco", "Nokia", "Juniper", "Ericsson", "Huawei", "Arista"]
            # Check the first part of the content and the filename.
            content_sample = doc.get_content()[:500].lower()
            file_name_info = doc.metadata.get("file_name", "").lower()
            for v in vendors:
                if v.lower() in content_sample or v.lower() in file_name_info:
                    doc_vendor = v
                    break

            # Only PDF SOPs are allowed in the production corpus.
            if not file_name_info.endswith(".pdf"):
                continue
            doc_nodes = self.pdf_chunker.get_nodes_from_documents([doc])
            
            for node in doc_nodes:
                # Extract alarm, vendor, severity, and node metadata.
                metadata = self.metadata_extractor._extract_metadata(node.get_content())
                node.metadata.update(metadata)
                
                # Use the document vendor when the chunk does not contain one.
                if "equipment_vendor" not in node.metadata and doc_vendor:
                    node.metadata["equipment_vendor"] = doc_vendor
                
                # Keep the filename so the source can be shown later.
                if "file_name" not in node.metadata:
                    node.metadata["file_name"] = doc.metadata.get("file_name", "Unknown")
                    
                # Explicitly prepend the file name to the chunk text so BM25 and Vector search always have context
                node.text = f"[Context: {node.metadata['file_name']}]\n" + node.text
            
            nodes.extend(doc_nodes)

        logger.info(f"Produced and enriched {len(nodes)} structural chunks.")

        logger.info("Data pipeline finished.")
        return nodes
