from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import os
import re

PDF_PATH = "data/raw/kerala_court_fee_act.pdf"
SAVE_PATH = "vectorstore/kerala_page_index"

def clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()

loader = PyPDFLoader(PDF_PATH)
pages = loader.load()

docs = []
for p in pages:
    text = clean_text(p.page_content)
    low = text.lower()

    # skip obvious junk
    if len(text) < 120:
        continue
    if "contents" in low and "chapter i" in low:
        continue

    docs.append(
        Document(
            page_content=text,
            metadata={
                "act_name": "KERALA_COURT_FEE",
                "source": PDF_PATH,
                "page": p.metadata.get("page"),
                "page_label": p.metadata.get("page_label"),
            },
        )
    )

print("Pages kept:", len(docs))

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(docs, embeddings)

os.makedirs("vectorstore", exist_ok=True)
vectorstore.save_local(SAVE_PATH)

print(f"Saved at {SAVE_PATH}")