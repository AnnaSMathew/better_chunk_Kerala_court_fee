from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import os
import re


def is_junk_page(text: str) -> bool:
    t = " ".join(text.split()).lower()

    junk_patterns = [
        "contents",
        "chapter i preliminary",
        "short title, extent and commencement",
        "this act may be called the kerala court-fees and suits valuation act",
    ]

    # Very short pages are often title/index noise
    if len(t) < 150:
        return True

    # Skip obvious contents/title pages
    if any(p in t for p in junk_patterns):
        return True

    return False


def detect_section_label(text: str) -> str:
    # Looks for patterns like "37. Partition suits"
    m = re.search(r"\b(\d+[A-Z]?)\.\s+([A-Za-z][^\n—\-]{3,80})", text)
    if m:
        return f"Section {m.group(1)}"
    return ""


# Load PDFs
ica_loader = PyPDFLoader("data/raw/indian_contract_act.pdf")
kerala_loader = PyPDFLoader("data/raw/kerala_court_fee_act.pdf")

ica_docs = ica_loader.load()
kerala_docs = kerala_loader.load()

# Add metadata + drop junk pages
clean_docs = []

for doc in ica_docs:
    if is_junk_page(doc.page_content):
        continue
    doc.metadata["act_name"] = "ICA"
    doc.metadata["section_hint"] = detect_section_label(doc.page_content)
    clean_docs.append(doc)

for doc in kerala_docs:
    if is_junk_page(doc.page_content):
        continue
    doc.metadata["act_name"] = "KERALA_COURT_FEE"
    doc.metadata["section_hint"] = detect_section_label(doc.page_content)
    clean_docs.append(doc)

print("Pages kept after cleanup:", len(clean_docs))

# Split
splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=120
)

chunks = splitter.split_documents(clean_docs)

# Remove chunks that are still mostly noise
filtered_chunks = []
for doc in chunks:
    text = " ".join(doc.page_content.split()).lower()
    if len(text) < 120:
        continue
    if text.startswith("contents") or "chapter i preliminary" in text:
        continue
    filtered_chunks.append(doc)

print("Final chunks kept:", len(filtered_chunks))

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Build vectorstore
vectorstore = FAISS.from_documents(filtered_chunks, embeddings)

os.makedirs("vectorstore", exist_ok=True)
vectorstore.save_local("vectorstore/legal_index")

print("Saved at vectorstore/legal_index")