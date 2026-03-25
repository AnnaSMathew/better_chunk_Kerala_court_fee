from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load PDFs

kerala_loader = PyPDFLoader("data/raw/kerala_court_fee_act.pdf")

ica_docs = ica_loader.load()
kerala_docs = kerala_loader.load()

all_docs = ica_docs + kerala_docs

# Split text into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

chunks = splitter.split_documents(all_docs)

print("Total chunks:", len(chunks))

# Save chunks preview
for i in range(5):
    print("\n--- Chunk", i, "---")
    print(chunks[i].page_content[:500])