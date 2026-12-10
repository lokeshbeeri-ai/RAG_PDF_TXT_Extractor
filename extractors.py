
from pathlib import Path
from io import BytesIO
from pypdf import PdfReader


def extract_document(file):

    filename = getattr(file, "name", str(file))
    extension = Path(filename).suffix.lower()

    # Read uploaded file directly
    if hasattr(file, "getvalue"):
        content = file.getvalue()

    elif isinstance(file, bytes):
        content = file

    else:
        content = Path(file).read_bytes()

    # Extract PDF text
    if extension == ".pdf":

        reader = PdfReader(BytesIO(content))
        text = ""

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

        return text

    # Extract TXT text
    elif extension == ".txt":

        return content.decode("utf-8-sig")

    else:
        raise ValueError("Only PDF and TXT files are supported.")
