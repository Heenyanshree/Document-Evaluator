import re
from io import BytesIO

try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None

try:
    import docx
except Exception:
    docx = None

def extract_text_from_file(uploaded_file):
    if uploaded_file is None:
        return ""
    bytes_data = uploaded_file.read()
    fname = uploaded_file.name.lower()

    if fname.endswith(".pdf") and PdfReader:
        try:
            reader = PdfReader(BytesIO(bytes_data))
            text = "\n".join([page.extract_text() or "" for page in reader.pages])
            return text
        except:
            return ""
    elif fname.endswith(".docx") and docx:
        try:
            document = docx.Document(BytesIO(bytes_data))
            return "\n".join([p.text for p in document.paragraphs])
        except:
            return ""
    elif fname.endswith(".txt"):
        return bytes_data.decode("utf-8", errors="ignore")
    return ""

def simple_text_clean(t):
    return re.sub(r'\s+', ' ', t).strip()
