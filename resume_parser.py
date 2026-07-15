import pdfplumber
from docx import Document
import os


def extract_text(file_path):
    """
    Extract text from PDF, DOCX or TXT resume.
    """

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":
        return extract_pdf(file_path)

    elif extension == ".docx":
        return extract_docx(file_path)

    elif extension == ".txt":
        return extract_txt(file_path)

    else:
        raise ValueError("Unsupported file format")


def extract_pdf(file_path):
    text = ""

    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    return text


def extract_docx(file_path):
    document = Document(file_path)

    text = []

    for paragraph in document.paragraphs:
        text.append(paragraph.text)

    return "\n".join(text)


def extract_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()


if __name__ == "__main__":

    path = input("Enter Resume Path: ")

    try:
        resume = extract_text(path)

        print("\n==============================")
        print("Resume Extracted Successfully")
        print("==============================\n")

        print(resume[:1500])

    except Exception as e:
        print("Error:", e)