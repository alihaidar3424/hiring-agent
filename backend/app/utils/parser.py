import PyPDF2
from io import BytesIO

def extract_text_from_pdf(file_content: bytes) -> str:
    """Extract text from PDF file"""
    pdf_file = BytesIO(file_content)
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text.strip()

def extract_text_from_txt(file_content: bytes) -> str:
    """Extract text from text file"""
    return file_content.decode('utf-8').strip()

def parse_resume(filename: str, content: bytes) -> str:
    """Parse resume based on file type"""
    if filename.lower().endswith('.pdf'):
        return extract_text_from_pdf(content)
    else:
        return extract_text_from_txt(content)
