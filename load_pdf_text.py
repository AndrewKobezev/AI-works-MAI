# import os
# from pypdf import PdfReader
#
# folder = 'E:\\ollama_chat\\analitika\\'
# documents = []
#
# for file in os.listdir(folder):
#     elif file.endswith('.pdf'):
#         reader = PdfReader("lsystems_rus.pdf")
#         number_of_pages = len(reader.pages)
#         page = reader.pages[0]
#         text = page.extract_text()
#         # после pdf остаются абзацы после окончания строки делаем замены
#         text = text.replace('\n', ' ') # замена абзацев на пробелы
#         text = text.replace('  ', ' ') # замена двух пробелов на один пробел
#         text = text.replace('   ', ' ') # замена трех пробелов на один пробел
#         text = text.replace(' .', '.') # замена пробела перед точкой
#         text = text.replace(' ,', ',') # замена пробела перед запятой


import re
import os
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

path = "files"

# Ollama embedding model
OLLAMA_MODEL = "qwen3-embedding:4b"  # "nomic-embed-text:latest"
OLLAMA_BASE_URL = "http://localhost:11434"  # по умолчанию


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


def extract_text_from_docx(docx_file):
    loader = Docx2txtLoader(docx_file)
    documents = loader.load()
    return documents


def extract_text_from_pdf(pdf_file):
    loader = PyPDFLoader(pdf_file)
    documents = loader.load()
    return documents


def clean_text(text):
    if text is None:
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def create_vector_store(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    docs = text_splitter.split_documents(documents)

    # ФИЛЬТР ПУСТЫХ ЧАНКОВ
    docs = [d for d in docs if len(d.page_content.strip()) > 20]

    print(f"Чанков после фильтрации: {len(docs)}")

    embeddings = OllamaEmbeddings(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
    )

    faiss_vector_store = FAISS.from_documents(docs, embeddings)

    return faiss_vector_store


def process_files(directory):
    docx_files, pdf_files = get_files_from_directory(directory)
    all_documents = []

    for docx_file in docx_files:
        print(f"Processing DOCX file: {docx_file}")
        docx_documents = extract_text_from_docx(docx_file)
        all_documents.extend(docx_documents)

    for pdf_file in pdf_files:
        print(f"Processing PDF file: {pdf_file}")
        pdf_documents = extract_text_from_pdf(pdf_file)
        all_documents.extend(pdf_documents)

    print(f"\nВсего документов (страниц/секций): {len(all_documents)}")

    faiss_vector_store = create_vector_store(all_documents)
    return faiss_vector_store


if __name__ == "__main__":
    # Убедитесь, что модель скачана:
    #   ollama pull tukia/text-embedding-multilingual-e5-small:latest

    faiss_vector_store = process_files(path)
    faiss_vector_store.save_local("weld_tks_v1")
    print("\nВекторное хранилище сохранено в ./weld_tks_v1")