import docx
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from docqa.ingest import chunk_blocks, load_blocks, load_documents  # noqa: E402


def test_markdown_chunks_keep_section_and_source(chunks):
    retours = [c for c in chunks if c.source == "politique_retours_fr.md"]
    assert any(c.section == "Délai de retour" and "14 jours" in c.text for c in retours)
    assert all(c.chunk_id.startswith("politique_retours_fr.md#") for c in retours)


def test_chunk_ids_are_unique(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_long_sections_are_split(tmp_path):
    long_text = "# Titre\n\n" + "\n\n".join("mot " * 50 for _ in range(4))
    path = tmp_path / "long.md"
    path.write_text(long_text, encoding="utf-8")
    result = chunk_blocks("long.md", load_blocks(path), max_words=120)
    assert len(result) == 2


def test_docx_loading(tmp_path):
    document = docx.Document()
    document.add_heading("Horaires", level=1)
    document.add_paragraph("Le bureau ouvre à 8 h 30.")
    path = tmp_path / "horaires.docx"
    document.save(path)
    result = load_documents(tmp_path)
    assert result[0].section == "Horaires"
    assert "8 h 30" in result[0].text


def test_pdf_loading_records_page(tmp_path):
    path = tmp_path / "note.pdf"
    with PdfPages(path) as pdf:
        for text in ("Page one text about invoices.", "Page two text about refunds."):
            figure = plt.figure()
            figure.text(0.1, 0.5, text)
            pdf.savefig(figure)
            plt.close(figure)
    result = load_documents(tmp_path)
    pages = {c.page for c in result}
    assert pages == {1, 2}
    assert any("refunds" in c.text and c.page == 2 for c in result)
