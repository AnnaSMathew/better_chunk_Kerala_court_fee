import os
from section_texts import SECTION_TEXTS
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

SAVE_DIR = "vectorstore/kerala_section_index"

def build_focused_vectorstore():
    docs = []
    for section_name, text in SECTION_TEXTS.items():
        docs.append(Document(
            page_content=text.strip(),
            metadata={
                "section_hint": section_name,
                "heading": section_name
            }
        ))

    print(f"Building vectorstore with {len(docs)} sections...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(docs, embeddings)
    os.makedirs("vectorstore", exist_ok=True)
    vectorstore.save_local(SAVE_DIR)

    print(f"Saved to {SAVE_DIR}")
    print("Done.")

if __name__ == "__main__":
    build_focused_vectorstore()