"""Unit tests for multi-format file, URL, and text loaders."""

import io
import unittest
from unittest.mock import Mock, patch
import zipfile

from backend.rag.loaders import (
    load_documents_from_bytes,
    load_documents_from_text,
    load_documents_from_url,
)


def _make_minimal_docx(paragraph_text: str, cell_text: str) -> bytes:
    buf = io.BytesIO()
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        f"<w:p><w:r><w:t>{paragraph_text}</w:t></w:r></w:p>"
        "<w:tbl><w:tr><w:tc>"
        f"<w:p><w:r><w:t>{cell_text}</w:t></w:r></w:p>"
        "</w:tc></w:tr></w:tbl>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml)
    return buf.getvalue()


def _make_minimal_xlsx() -> bytes:
    buf = io.BytesIO()
    shared = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<si><t>Product</t></si>"
        "<si><t>Widget</t></si>"
        "</sst>"
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheets><sheet name="Sales" sheetId="1" r:id="rId1" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/></sheets>'
        "</workbook>"
    )
    sheet1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="inlineStr"><is><t>Price</t></is></c></row>'
        '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2"><v>42</v></c></row>'
        "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", shared)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)
    return buf.getvalue()


class TestMultiFormatLoaders(unittest.TestCase):
    def test_text_markdown_json_yaml(self):
        md_docs = load_documents_from_bytes(b"# Heading\nSome notes", "readme.md")
        self.assertIn("Heading", md_docs[0].page_content)

        json_docs = load_documents_from_bytes(b'{"project": "RAG", "v": 2}', "config.json")
        self.assertIn('"project": "RAG"', json_docs[0].page_content)

        jsonl_docs = load_documents_from_bytes(b'{"a": 1}\n{"b": 2}\n', "events.jsonl")
        self.assertIn('"b": 2', jsonl_docs[0].page_content)

        yaml_docs = load_documents_from_bytes(b"name: chatbot\nport: 8501\n", "app.yaml")
        self.assertIn("name: chatbot", yaml_docs[0].page_content)

    def test_csv_and_tsv(self):
        csv_docs = load_documents_from_bytes(b"name,role\nAlice,Engineer\nBob,PM\n", "team.csv")
        self.assertEqual(len(csv_docs), 1)
        self.assertIn("Alice", csv_docs[0].page_content)
        self.assertEqual(csv_docs[0].metadata["row_start"], 1)

        tsv_docs = load_documents_from_bytes(b"city\tcountry\nPune\tIndia\n", "places.tsv")
        self.assertIn("Pune", tsv_docs[0].page_content)

    def test_html_and_xml(self):
        html_bytes = b"<html><head><title>Test</title><script>bad()</script></head><body><h1>Hello</h1></body></html>"
        html_docs = load_documents_from_bytes(html_bytes, "page.html")
        self.assertIn("Title: Test", html_docs[0].page_content)
        self.assertIn("Hello", html_docs[0].page_content)
        self.assertNotIn("bad()", html_docs[0].page_content)

        xml_docs = load_documents_from_bytes(b"<root><item>Alpha</item></root>", "data.xml")
        self.assertIn("Alpha", xml_docs[0].page_content)

    def test_docx_and_xlsx(self):
        docx_docs = load_documents_from_bytes(_make_minimal_docx("Intro paragraph", "Table cell"), "spec.docx")
        self.assertIn("Intro paragraph", docx_docs[0].page_content)
        self.assertIn("Table cell", docx_docs[0].page_content)

        xlsx_docs = load_documents_from_bytes(_make_minimal_xlsx(), "report.xlsx")
        self.assertEqual(xlsx_docs[0].metadata["sheet"], "Sales")
        self.assertIn("Product | Price", xlsx_docs[0].page_content)
        self.assertIn("Widget | 42", xlsx_docs[0].page_content)

    def test_unsupported_extension_raises(self):
        with self.assertRaises(ValueError):
            load_documents_from_bytes(b"binary", "archive.exe")

    def test_url_and_raw_text_loaders(self):
        mock_resp = Mock()
        mock_resp.raise_for_status = Mock()
        mock_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
        mock_resp.content = b"<html><title>Docs</title><body><p>Guide text</p></body></html>"
        mock_resp.text = mock_resp.content.decode("utf-8")

        with patch("backend.rag.loaders.web.requests.get", return_value=mock_resp):
            src, docs = load_documents_from_url("https://example.com/docs")
            self.assertEqual(src, "https://example.com/docs")
            self.assertIn("Guide text", docs[0].page_content)

        with self.assertRaises(ValueError):
            load_documents_from_url("ftp://example.com/file")

        title, text_docs = load_documents_from_text("Meeting action items", title="Standup")
        self.assertEqual(title, "Standup")
        self.assertEqual(text_docs[0].page_content, "Meeting action items")


if __name__ == "__main__":
    unittest.main()
