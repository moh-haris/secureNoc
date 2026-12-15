import os
import re
from typing import List, Dict, Any, Optional

from llama_index.core.schema import TextNode, BaseNode
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.extractors import BaseExtractor


class TelecomMetadataExtractor(BaseExtractor):
    """Extract basic telecom metadata from a chunk with regular expressions."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    async def aextract(self, nodes: List[BaseNode]) -> List[Dict[str, Any]]:
        """Extract metadata from nodes."""
        metadata_list = []
        for node in nodes:
            metadata = self._extract_metadata(node.get_content())
            metadata_list.append(metadata)
        return metadata_list

    def _extract_metadata(self, text: str) -> Dict[str, Any]:
        """Apply regex patterns to find specific telecom entities."""
        metadata = {}

        # Match alarm codes such as ALARM_CODE_404 and ALARM_501.
        alarm_match = re.search(r'ALARM(?:_CODE)?_(\d+)', text, re.IGNORECASE)
        if alarm_match:
            metadata["alarm_code"] = alarm_match.group(1)

        # Match a supported equipment vendor.
        vendors = ["Cisco", "Nokia", "Juniper", "Ericsson", "Huawei", "Arista"]
        for vendor in vendors:
            if vendor.lower() in text.lower():
                metadata["equipment_vendor"] = vendor
                break

        # The pipeline can add the document vendor when this is missing.

        # Match the alarm severity.
        severity_match = re.search(r'Severity:\s*(Critical|Major|Minor|Warning)', text, re.IGNORECASE)
        if severity_match:
            metadata["severity"] = severity_match.group(1).title()

        # Match the node ID.
        node_match = re.search(r'NodeID:\s*([\w-]+)', text, re.IGNORECASE)
        if node_match:
            metadata["node_id"] = node_match.group(1)

        return metadata


class RegexSOPParser:
    """Custom Node Parser to chunk SOP PDFs using structural anchor words.

    Section headers in the generated SOP PDFs are rendered on their own line
    (e.g. ``\\nDescription\\n``). The same words also appear inline inside
    command rows (e.g. ``Command: ..., Description: ...``), so the split is
    anchored to whole lines only. Otherwise every inline ``Description:`` would
    start a bogus section and fragment the procedure.
    """

    def __init__(self):
        self.sections = [
            "Description",
            "Pre-requisite Checks",
            "Potential Root Causes",
            "Diagnostic Commands & Expected Outputs",
            "Resolution Steps",
            "Post-Check Verification",
            "Roll-back Procedures"
        ]
        # Match a section title only when it occupies an entire line.
        self.pattern = re.compile(
            r'^[ \t]*(' + '|'.join(re.escape(s) for s in self.sections) + r')[ \t]*$',
            re.MULTILINE,
        )

    def get_nodes_from_documents(self, documents: List[Any], **kwargs) -> List[BaseNode]:
        nodes = []
        for doc in documents:
            text = doc.get_content()

            # re.split with one capture group yields [preamble, title1, body1, title2, body2, ...]
            parts = self.pattern.split(text)

            # Keep sections as an ordered list so repeated titles never overwrite each other.
            sections = [("Header", parts[0])]
            for i in range(1, len(parts) - 1, 2):
                sections.append((parts[i].strip(), parts[i + 1]))

            # Create a node for each structural section
            for title, content in sections:
                if content.strip():
                    metadata = doc.metadata.copy()
                    metadata["section"] = title
                    node = TextNode(
                        text=f"[{title}]\n{content.strip()}",
                        metadata=metadata
                    )
                    nodes.append(node)

        return nodes


def get_pdf_chunker():
    """Return a regex-based structural parser for SOP PDFs."""
    return RegexSOPParser()
