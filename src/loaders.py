from pypdf import PdfReader


def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def load_log(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()
