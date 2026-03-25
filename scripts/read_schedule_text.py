from pypdf import PdfReader

PDF_PATH = "data/raw/kerala_court_fee_act.pdf"

# Original PDF schedule pages
START_PAGE = 33   # human numbering
END_PAGE = 45    # human numbering

reader = PdfReader(PDF_PATH)

print(f"Total pages in PDF: {len(reader.pages)}")
print(f"Reading pages {START_PAGE} to {END_PAGE}...\n")

for page_num in range(START_PAGE - 1, END_PAGE):
    page = reader.pages[page_num]
    text = page.extract_text() or ""

    print("\n" + "=" * 80)
    print(f"PDF PAGE {page_num + 1}")
    print("=" * 80)

    # print only first 3000 chars per page so terminal doesn't explode
    print(text[:3000])

    print("\n")
