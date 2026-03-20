from PyPDF2 import PdfReader

def get_pdf_text(pdf_file) -> str:
    """Extracts text from an uploaded PDF file."""
    text = ""
    pdf_reader = PdfReader(pdf_file)
    for page in pdf_reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text
