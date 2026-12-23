"""Office document loaders for DOCX and XLSX files."""

import io
from pathlib import Path
import zipfile

from langchain_core.documents import Document
from lxml import etree

OFFICE_EXTENSIONS = {"docx", "xlsx"}


def load_docx_bytes(file_bytes: bytes, filename: str) -> list[Document]:
    """Extract paragraphs and tables from a DOCX archive."""
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
        if "word/document.xml" not in archive.namelist():
            raise ValueError(f"Invalid DOCX file '{filename}': missing word/document.xml.")
        xml_bytes = archive.read("word/document.xml")

    root = etree.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    blocks: list[str] = []

    for para in root.xpath(".//w:body/w:p", namespaces=ns):
        text = "".join(para.xpath(".//w:t/text()", namespaces=ns)).strip()
        if text:
            blocks.append(text)

    for tbl in root.xpath(".//w:body/w:tbl", namespaces=ns):
        for row in tbl.xpath(".//w:tr", namespaces=ns):
            cells = [
                "".join(cell.xpath(".//w:t/text()", namespaces=ns)).strip()
                for cell in row.xpath(".//w:tc", namespaces=ns)
            ]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                blocks.append(row_text)

    content = "\n\n".join(blocks)
    if not content.strip():
        return []
    return [Document(page_content=content, metadata={"source_filename": filename})]


def load_xlsx_bytes(file_bytes: bytes, filename: str) -> list[Document]:
    """Extract per-sheet rows from an XLSX workbook."""
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
        names = set(archive.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = etree.fromstring(archive.read("xl/sharedStrings.xml"))
            for si in ss_root.xpath("//*[local-name()='si']"):
                shared_strings.append("".join(si.xpath(".//*[local-name()='t']/text()")))

        sheet_titles: list[str] = []
        if "xl/workbook.xml" in names:
            wb_root = etree.fromstring(archive.read("xl/workbook.xml"))
            sheet_titles = [
                el.get("name", "")
                for el in wb_root.xpath("//*[local-name()='sheet']")
            ]

        sheet_paths = sorted(
            name
            for name in names
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        )
        if not sheet_paths:
            raise ValueError(f"Invalid XLSX file '{filename}': no worksheets found.")

        docs: list[Document] = []
        for idx, sheet_path in enumerate(sheet_paths):
            sheet_name = (
                sheet_titles[idx]
                if idx < len(sheet_titles) and sheet_titles[idx]
                else Path(sheet_path).stem
            )
            ws_root = etree.fromstring(archive.read(sheet_path))
            rows_text: list[str] = []
            for row in ws_root.xpath("//*[local-name()='row']"):
                row_vals: list[str] = []
                for cell in row.xpath("./*[local-name()='c']"):
                    cell_type = cell.get("t")
                    if cell_type == "inlineStr":
                        val = "".join(cell.xpath(".//*[local-name()='t']/text()"))
                    else:
                        v_nodes = cell.xpath("./*[local-name()='v']/text()")
                        raw_val = v_nodes[0] if v_nodes else ""
                        if cell_type == "s" and raw_val.isdigit():
                            s_idx = int(raw_val)
                            val = (
                                shared_strings[s_idx]
                                if s_idx < len(shared_strings)
                                else raw_val
                            )
                        else:
                            val = raw_val
                    if val != "":
                        row_vals.append(val)
                if row_vals:
                    rows_text.append(" | ".join(row_vals))

            if rows_text:
                docs.append(
                    Document(
                        page_content=f"Sheet: {sheet_name}\n" + "\n".join(rows_text),
                        metadata={"source_filename": filename, "sheet": sheet_name},
                    )
                )
        return docs
