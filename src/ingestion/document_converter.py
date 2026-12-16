"""
Docling-based Document Converter — Phase 2 Tasks 2.1–2.6

Unified document processing pipeline using Docling with EasyOCR:
  - Format detection (digital PDF vs. scanned image)
  - Text extraction preserving reading order
  - OCR via EasyOCR for scanned/image PDFs
  - Layout analysis via DocLayNet model
  - Table extraction via TableFormer model

Memory Strategy:
  The Docling DocumentConverter loads heavy ML models (layout, table, OCR).
  This service supports explicit load/unload to free RAM between pipeline stages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import structlog

from src.config import settings
from src.ingestion.memory_utils import free_memory

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Data classes for structured conversion output
# ---------------------------------------------------------------------------

@dataclass
class TableData:
    """Extracted table with its content and provenance."""
    content_markdown: str
    page_number: int | None = None
    caption: str | None = None


@dataclass
class PageContent:
    """Content of a single page."""
    page_number: int
    text: str
    tables: list[TableData] = field(default_factory=list)
    title: str | None = None
    diseases: list[str] = field(default_factory=list)
    is_front_matter: bool = False


@dataclass
class ProcessedDocument:
    """
    Result of converting a document through Docling.
    Contains structured text, tables, and metadata.
    """
    source_path: str
    full_text: str  # Complete text in reading order (markdown)
    pages: list[PageContent]
    tables: list[TableData]
    total_pages: int
    format_type: str  # 'digital_pdf', 'scanned_pdf', 'image', 'xml'
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Document Converter Service
# ---------------------------------------------------------------------------

class DocumentConverterService:
    """
    Wraps Docling's DocumentConverter with memory-conscious lifecycle management.

    Usage:
        service = DocumentConverterService()
        doc = service.convert_pdf("path/to/file.pdf")
        service.unload()  # Free ~2GB RAM from ML models
    """

    def __init__(self) -> None:
        self._converter = None

    def _load_converter(self) -> None:
        """Lazy-load the Docling converter with EasyOCR + TableFormer."""
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            EasyOcrOptions,
            PdfPipelineOptions,
        )
        from docling.document_converter import DocumentConverter, PdfFormatOption

        logger.info("loading_docling_converter")

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = settings.ingestion.ocr_enabled
        pipeline_options.do_table_structure = settings.ingestion.table_extraction_enabled

        if settings.ingestion.ocr_enabled:
            pipeline_options.ocr_options = EasyOcrOptions(
                lang=settings.ingestion.ocr_languages,
                use_gpu=settings.ingestion.ocr_use_gpu,
                confidence_threshold=settings.ingestion.ocr_confidence_threshold,
                force_full_page_ocr=False,
            )

        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                ),
            },
        )
        logger.info("docling_converter_loaded")

    def unload(self) -> None:
        """Explicitly unload the converter and free memory."""
        if self._converter is not None:
            logger.info("unloading_docling_converter")
            del self._converter
            self._converter = None
            free_memory()

    @property
    def is_loaded(self) -> bool:
        return self._converter is not None

    def convert_pdf(self, file_path: str | Path) -> ProcessedDocument:
        """
        Convert a PDF file to structured ProcessedDocument.

        Handles both digital and scanned PDFs automatically via Docling.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        if self._converter is None:
            self._load_converter()

        logger.info("converting_pdf", path=str(file_path))
        result = self._converter.convert(str(file_path))
        doc = result.document

        # Extract full markdown text
        full_text = doc.export_to_markdown()

        # Extract page-level content and tables
        pages: dict[int, PageContent] = {}
        tables: list[TableData] = []

        for item, _level in doc.iterate_items():
            # Determine page number from provenance
            page_no = None
            if hasattr(item, "prov") and item.prov:
                page_no = item.prov[0].page_no

            # Ensure page exists in our mapping
            if page_no is not None and page_no not in pages:
                pages[page_no] = PageContent(page_number=page_no, text="")

            # Check if this is a table
            item_type = type(item).__name__
            text_content = getattr(item, "text", "")

            if item_type == "TableItem":
                # Export table to markdown
                table_md = text_content
                if hasattr(item, "export_to_markdown"):
                    table_md = item.export_to_markdown()

                table_data = TableData(
                    content_markdown=table_md,
                    page_number=page_no,
                )
                tables.append(table_data)

                if page_no is not None and page_no in pages:
                    pages[page_no].tables.append(table_data)
            else:
                # Regular text content
                if page_no is not None and page_no in pages and text_content:
                    pages[page_no].text += text_content + "\n"

        # Sort pages
        sorted_pages = sorted(pages.values(), key=lambda p: p.page_number)
        total_pages = len(sorted_pages) or 1

        # Determine format type
        format_type = self._detect_format(file_path, full_text)

        logger.info(
            "pdf_converted",
            path=str(file_path),
            pages=total_pages,
            tables=len(tables),
            format=format_type,
            text_length=len(full_text),
        )

        return ProcessedDocument(
            source_path=str(file_path),
            full_text=full_text,
            pages=sorted_pages,
            tables=tables,
            total_pages=total_pages,
            format_type=format_type,
        )

    def _detect_format(self, file_path: Path, extracted_text: str) -> str:
        """Classify the document format based on the extraction result."""
        suffix = file_path.suffix.lower()
        if suffix in (".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"):
            return "image"
        if suffix == ".xml":
            return "xml"
        if suffix == ".json":
            return "stw_json"
        if suffix == ".md":
            return "stw_md"
        # For PDFs, Docling handles both digital and scanned transparently.
        # We classify based on text density as a heuristic.
        return "digital_pdf" if len(extracted_text) > 100 else "scanned_pdf"


def convert_pubmed_xml(xml_path: str | Path) -> ProcessedDocument:
    """
    Parse PubMed JATS XML into a ProcessedDocument.

    PubMed articles are structured XML, not PDFs, so we parse them directly
    using lxml/BeautifulSoup rather than Docling.
    No heavy models are loaded for this path.
    """
    from bs4 import BeautifulSoup

    xml_path = Path(xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"XML not found: {xml_path}")

    logger.info("parsing_pubmed_xml", path=str(xml_path))
    raw_xml = xml_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(raw_xml, "lxml-xml")

    # Extract article metadata
    title_tag = soup.find("article-title")
    title = title_tag.get_text(strip=True) if title_tag else "Untitled"

    pub_year = None
    for pub_date in soup.find_all("pub-date"):
        year_tag = pub_date.find("year")
        if year_tag and year_tag.get_text(strip=True).isdigit():
            pub_year = int(year_tag.get_text(strip=True))
            break
    journal_tag = soup.find("journal-title")
    journal = journal_tag.get_text(strip=True) if journal_tag else None

    abstract_tag = soup.find("abstract")
    abstract = abstract_tag.get_text(separator="\n", strip=True) if abstract_tag else ""

    # Extract sections from the body
    sections: list[tuple[str, str]] = []
    body = soup.find("body")
    if body:
        for sec in body.find_all("sec", recursive=False):
            sec_title_tag = sec.find("title")
            sec_title = sec_title_tag.get_text(strip=True) if sec_title_tag else ""
            sec_text = sec.get_text(separator="\n", strip=True)
            # Remove the title from the text to avoid duplication
            if sec_title and sec_text.startswith(sec_title):
                sec_text = sec_text[len(sec_title):].strip()
            sections.append((sec_title, sec_text))

    # Build full text in markdown format
    parts = [f"# {title}", ""]
    if abstract:
        parts.extend(["## Abstract", abstract, ""])
    for sec_title, sec_text in sections:
        if sec_title:
            parts.extend([f"## {sec_title}", sec_text, ""])
        else:
            parts.extend([sec_text, ""])

    full_text = "\n".join(parts)

    # Create page content (PubMed XML doesn't have real pages, treat as single page)
    pages = [PageContent(page_number=1, text=full_text)]

    # Extract tables
    tables: list[TableData] = []
    for table_wrap in soup.find_all("table-wrap"):
        caption_tag = table_wrap.find("caption")
        caption = caption_tag.get_text(strip=True) if caption_tag else None
        table_tag = table_wrap.find("table")
        table_text = table_tag.get_text(separator=" | ", strip=True) if table_tag else ""
        tables.append(TableData(content_markdown=table_text, page_number=1, caption=caption))

    logger.info(
        "pubmed_xml_parsed",
        title=title[:80],
        sections=len(sections),
        tables=len(tables),
        text_length=len(full_text),
    )

    return ProcessedDocument(
        source_path=str(xml_path),
        full_text=full_text,
        pages=pages,
        tables=tables,
        total_pages=1,
        format_type="xml",
        metadata={
            "title": title,
            "abstract": abstract[:200] if abstract else "",
            "publication_year": pub_year,
            "journal": journal,
        },
    )


_FRONT_MATTER_MARKERS = (
    "cover", "copyright", "citation", "disclaimer", "foreword", "preface", "contents",
    "acknowledg", "message", "abbreviation", "contributors", "editor",
)
_STW_TITLE_PREFIX_RE = re.compile(
    r"^\s*standard\s+treatment\s+workflow\s*(\(stw\))?\s*(for\s+(the\s+)?management\s+of\s+)?",
    re.IGNORECASE,
)


_ICD_CODE_RE = re.compile(r"\s*\bICD[\s-]*(10)?[\s-]*[A-Z]\d{2}(\.\d+)?\b", re.IGNORECASE)


def is_front_matter_page(meta: dict) -> bool:
    """True for cover, foreword, contents and similar pages."""
    label = " ".join(str(meta.get(k) or "") for k in ("section", "document_type")).lower()
    return any(marker in label for marker in _FRONT_MATTER_MARKERS)


def clean_stw_page_title(title: str | None) -> str | None:
    """Strip the STW prefix and ICD code from a page title."""
    if not title or not title.strip():
        return None
    cleaned = _STW_TITLE_PREFIX_RE.sub("", title)
    cleaned = _ICD_CODE_RE.sub("", cleaned).strip(" -:,")
    if cleaned.isupper():
        cleaned = cleaned.title()
    return cleaned or title.strip()


def convert_stw_json(json_path: str | Path) -> ProcessedDocument:
    """
    Parse pre-extracted STW (Standard Treatment Workflow) JSON into a ProcessedDocument.

    STW JSON files contain page-by-page OCR extraction results with metadata,
    tables, figures, and workflow descriptions.
    Each page in the JSON becomes a PageContent item, enabling page-as-chunk processing.
    """
    import json

    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"STW JSON not found: {json_path}")

    logger.info("parsing_stw_json", path=str(json_path))
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list of page objects in {json_path}")

    pages: list[PageContent] = []
    tables: list[TableData] = []
    full_text_parts: list[str] = []

    doc_title = "Standard Treatment Workflows of India"
    doc_disease: list[str] = []
    doc_org: list[str] = []
    first_meta = data[0].get("metadata", {}) if data else {}
    first_source = data[0].get("source", {}) if data else {}

    for idx, page_item in enumerate(data):
        page_no = page_item.get("page_number", idx + 1)
        meta = page_item.get("metadata", {})
        content = page_item.get("content", {})

        # Extract doc-level metadata if not yet found
        if meta.get("title") and doc_title == "Standard Treatment Workflows of India":
            doc_title = meta["title"]
        if meta.get("disease") and not doc_disease:
            doc_disease = meta["disease"]
        if meta.get("organization") and not doc_org:
            doc_org = meta["organization"]

        # Page text
        page_text = content.get("text", "").strip()
        workflow_desc = content.get("workflow_description", "").strip()
        if workflow_desc:
            page_text = f"{page_text}\n\nWorkflow Description:\n{workflow_desc}"

        section = meta.get("section")
        page_header = f"## Page {page_no}" + (f": {section}" if section else "")
        full_text_parts.append(f"{page_header}\n\n{page_text}\n")

        # Table detection
        page_tables = []
        if content.get("has_table"):
            table_entry = TableData(
                content_markdown=page_text,
                page_number=page_no,
                caption=f"Table on page {page_no}",
            )
            tables.append(table_entry)
            page_tables.append(table_entry)

        pages.append(
            PageContent(
                page_number=page_no,
                text=page_text,
                tables=page_tables,
                title=clean_stw_page_title(meta.get("title")),
                diseases=[d for d in (meta.get("disease") or []) if isinstance(d, str) and d.strip()],
                is_front_matter=is_front_matter_page(meta),
            )
        )

    full_text = f"# {doc_title}\n\n" + "\n".join(full_text_parts)

    logger.info(
        "stw_json_parsed",
        path=str(json_path),
        title=doc_title,
        pages=len(pages),
        tables=len(tables),
        text_length=len(full_text),
    )

    return ProcessedDocument(
        source_path=str(json_path),
        full_text=full_text,
        pages=pages,
        tables=tables,
        total_pages=len(pages),
        format_type="stw_json",
        metadata={
            "title": doc_title,
            "disease": doc_disease,
            "organization": doc_org,
            "total_pages": len(pages),
            "version": first_meta.get("version"),
            "publication_date": first_meta.get("publication_date"),
            "source_filename": first_source.get("filename"),
            "source_url": first_source.get("source_url"),
        },
    )


def convert_stw_markdown(md_path: str | Path) -> ProcessedDocument:
    """
    Parse STW markdown files (separated by page headers like '# STW Page X').
    """
    import re

    md_path = Path(md_path)
    if not md_path.exists():
        raise FileNotFoundError(f"STW Markdown not found: {md_path}")

    raw_text = md_path.read_text(encoding="utf-8")
    page_blocks = re.split(r"(?m)^# STW Page\s+(\d+)", raw_text)

    pages: list[PageContent] = []
    if len(page_blocks) > 1:
        for i in range(1, len(page_blocks), 2):
            page_no = int(page_blocks[i])
            page_content = page_blocks[i + 1].strip()
            pages.append(PageContent(page_number=page_no, text=page_content))
    else:
        pages.append(PageContent(page_number=1, text=raw_text))

    return ProcessedDocument(
        source_path=str(md_path),
        full_text=raw_text,
        pages=pages,
        tables=[],
        total_pages=len(pages),
        format_type="stw_md",
        metadata={"total_pages": len(pages)},
    )

