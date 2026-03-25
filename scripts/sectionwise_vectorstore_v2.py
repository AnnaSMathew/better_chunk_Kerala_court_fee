import os
import re
from typing import List, Dict

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


PDF_PATH = "data/raw/kerala_court_fee_act_clean.pdf"
SAVE_DIR = "vectorstore/kerala_section_index"


def clean_text(text: str) -> str:
    """Normalize extracted PDF text."""
    if not text:
        return ""

    text = text.replace("\u00ad", "")   # soft hyphen
    text = text.replace("\uf0b7", " ")  # bullets if any
    text = text.replace("\r", "\n")

    # Remove repeated spaces/tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{2,}", "\n", text)

    return text.strip()


def read_pdf_pages(pdf_path: str) -> List[Dict]:
    """Read PDF page by page and keep page number + cleaned text."""
    reader = PdfReader(pdf_path)
    pages = []

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = clean_text(text)
        pages.append({
            "page_num": i,
            "text": text
        })

    return pages


def extract_main_body(pages):
    """
    Clean PDF already starts from the main Act.
    Keep all pages as main body.
    """
    return pages

def strip_footnotes_and_noise(text: str) -> str:
    """
    Remove obvious amendment note lines like:
    '1. Inserted by Act 6 of 1991.'
    '2. Substituted by Act 6 of 1991.'
    """
    cleaned_lines = []
    for line in text.split("\n"):
        line_stripped = line.strip()

        # Skip amendment-note lines
        if re.match(r"^\d+\.\s+(Inserted|Substituted|Added|Omitted|Amended)\b", line_stripped, re.IGNORECASE):
            continue

        # Skip standalone chapter labels that are too noisy only if isolated
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def extract_sections_from_pages(main_pages: List[Dict]) -> List[Dict]:
    """
    Extract sections page by page using line-start section headings.

    Works for headings like:
    22. Suits for money.—
    4A. Levy of fee at the time of institution of suit.—
    """
    section_heading_pattern = re.compile(
        r"^\s*(\d+[A-Z]?)\.\s+(.+?)$"
    )

    sections = []
    current_section_no = None
    current_title = None
    current_lines = []
    current_page_start = None

    def flush_current():
        nonlocal current_section_no, current_title, current_lines, current_page_start

        if current_section_no and current_lines:
            full_text = "\n".join(current_lines).strip()
            full_text = strip_footnotes_and_noise(full_text)
            full_text = clean_text(full_text)

            # Keep only meaningful sections
            if len(full_text) > 80:
                sections.append({
                    "section_number": current_section_no,
                    "section_title": current_title,
                    "text": full_text,
                    "page_start": current_page_start,
                    "act_name": "KERALA_COURT_FEE"
                })

        current_section_no = None
        current_title = None
        current_lines = []
        current_page_start = None

    for page in main_pages:
        page_num = page["page_num"]
        lines = page["text"].split("\n")

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue

            # Ignore chapter headings
            if line.upper().startswith("CHAPTER "):
                continue

            # Detect real section heading
            match = section_heading_pattern.match(line)
            if match:
                sec_no = match.group(1).strip()
                sec_title = match.group(2).strip()

                # Skip bogus matches like page numbers or amendment notes
                if len(sec_title) < 3:
                    continue
                if sec_title.lower().startswith(("inserted by", "substituted by", "added by", "omitted by")):
                    continue

                # New section found
                flush_current()
                current_section_no = sec_no
                current_title = sec_title
                current_page_start = page_num
                current_lines = [line]
            else:
                # continuation of current section
                if current_section_no:
                    current_lines.append(line)

    flush_current()
    return sections


def merge_broken_sections(sections: List[Dict]) -> List[Dict]:
    """
    Optional cleanup:
    If extraction produced duplicate consecutive section numbers,
    merge them into one.
    """
    if not sections:
        return sections

    merged = [sections[0]]

    for sec in sections[1:]:
        prev = merged[-1]
        if sec["section_number"] == prev["section_number"]:
            prev["text"] = prev["text"] + "\n" + sec["text"]
        else:
            merged.append(sec)

    return merged


def sections_to_documents(sections: List[Dict]) -> List[Document]:
    docs = []
    for sec in sections:
        docs.append(
            Document(
                page_content=sec["text"],
                metadata={
                    "act_name": sec["act_name"],
                    "source": PDF_PATH,
                    "section_no": sec["section_number"],
                    "section_hint": f"Section {sec['section_number']}",
                    "heading": sec["section_title"],
                    "page_start": sec["page_start"],
                }
            )
        )
    return docs


def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found at: {PDF_PATH}")

    print("Reading PDF...")
    pages = read_pdf_pages(PDF_PATH)
    print(f"Total PDF pages read: {len(pages)}")

    print("Extracting main body...")
    main_pages = extract_main_body(pages)
    print(f"Main body pages kept: {len(main_pages)}")

    print("Extracting sections...")
    sections = extract_sections_from_pages(main_pages)
    sections = merge_broken_sections(sections)

    print(f"Total extracted sections: {len(sections)}")
    print("\nPreview of extracted sections:\n")

    for sec in sections[:15]:
        print(f"Section {sec['section_number']} - {sec['section_title']} (Page {sec['page_start']})")

    # Helpful preview for your main use-cases
    print("\nKey target sections:\n")
    target_sections = {"22", "25", "27", "37", "38", "40", "42", "50"}
    for sec in sections:
        if sec["section_number"] in target_sections:
            print(f"Section {sec['section_number']} - {sec['section_title']} (Page {sec['page_start']})")

    print("\nConverting to LangChain documents...")
    docs = sections_to_documents(sections)
    print(f"Documents prepared: {len(docs)}")

    print("\nLoading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Building FAISS vectorstore...")
    vectorstore = FAISS.from_documents(docs, embeddings)

    os.makedirs("vectorstore", exist_ok=True)
    vectorstore.save_local(SAVE_DIR)

    print(f"\nSaved vectorstore to: {SAVE_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()