import re
import os

from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker



# =========================
# CONFIG
# =========================
path = "files"

OLLAMA_MODEL = "qwen3-embedding:4b"
OLLAMA_BASE_URL = "http://localhost:11434"


# =========================
# FILE DISCOVERY
# =========================
def get_files_from_directory(directory):
    docx_files = []
    pdf_files = []

    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.docx'):
                docx_files.append(os.path.join(root, file))
            elif file.endswith('.pdf'):
                pdf_files.append(os.path.join(root, file))

    return docx_files, pdf_files


# =========================
# LOADERS
# =========================
def extract_text_from_docx(docx_file):
    loader = Docx2txtLoader(docx_file)
    return loader.load()


def extract_text_from_pdf(pdf_file):
    try:
        print(f"[Unstructured] {pdf_file}")
        loader = UnstructuredPDFLoader(
            pdf_file,
            mode="elements",
            languages=["rus", "eng"]  # 🔥 ВАЖНО
        )
        return loader.load()

    except Exception as e:
        print(f"Unstructured failed: {e}")

    try:
        print(f"[PDFPlumber] {pdf_file}")
        loader = PDFPlumberLoader(pdf_file)
        return loader.load()

    except Exception as e:
        print(f"PDFPlumber failed: {e}")

    try:
        print(f"[PyPDF] {pdf_file}")
        loader = PyPDFLoader(pdf_file)
        return loader.load()

    except Exception as e:
        print(f"PyPDF failed: {e}")

    print(f"❌ FAILED TO PARSE: {pdf_file}")
    return []


# =========================
# CLEANING
# =========================
def clean_text(text):
    if not text:
        return ""

    # Удаляем null-символы
    text = text.replace("\x00", " ")

    # Убираем переносы слов: мето-\nд → метод
    text = re.sub(r'-\n', '', text)

    # Перенос строки внутри абзаца → пробел
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)

    # Множественные переносы → абзацы
    text = re.sub(r'\n{2,}', '\n\n', text)

    # Лишние пробелы
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def remove_noise(text):
    patterns = [
        r'Page \d+',
        r'Рис\.\s*\d+',
        r'Рисунок\s*\d+',
        r'\[\d+\]',          # ссылки [1]
        r'©.*',
    ]

    for p in patterns:
        text = re.sub(p, '', text)

    return text


# =========================
# PROCESS DOCUMENTS
# =========================
def process_documents(documents, source_path):
    processed = []

    for doc in documents:
        text = doc.page_content

        text = clean_text(text)
        text = remove_noise(text)

        if len(text) < 30:
            continue

        doc.page_content = text
        doc.metadata["source"] = source_path

        processed.append(doc)

    return processed


# =========================
# VECTOR STORE
# =========================
def create_vector_store(documents):

    embeddings = OllamaEmbeddings(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
    )

    # 🔥 Semantic chunking
    text_splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",  # стабильный режим
        breakpoint_threshold_amount=95           # чувствительность (90-95 норм)
    )

    docs = text_splitter.split_documents(documents)

    # Фильтр
    docs = [
        d for d in docs
        if len(d.page_content.strip()) > 50
    ]

    print(f"Чанков после semantic split: {len(docs)}")

    vector_store = FAISS.from_documents(docs, embeddings)

    return vector_store


# =========================
# MAIN PIPELINE
# =========================
def process_files(directory):
    docx_files, pdf_files = get_files_from_directory(directory)

    all_documents = []

    # DOCX
    for docx_file in docx_files:
        print(f"Processing DOCX: {docx_file}")

        docs = extract_text_from_docx(docx_file)
        docs = process_documents(docs, docx_file)

        all_documents.extend(docs)

    # PDF
    for pdf_file in pdf_files:
        print(f"Processing PDF: {pdf_file}")

        docs = extract_text_from_pdf(pdf_file)
        docs = process_documents(docs, pdf_file)

        all_documents.extend(docs)

    print(f"\nВсего обработанных документов: {len(all_documents)}")

    faiss_vector_store = create_vector_store(all_documents)

    return faiss_vector_store


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":

    faiss_vector_store = process_files(path)

    faiss_vector_store.save_local("weld_tks_v1")

    print("\nВекторное хранилище сохранено в ./weld_tks_v1")