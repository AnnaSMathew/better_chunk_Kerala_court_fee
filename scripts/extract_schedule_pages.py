from pypdf import PdfReader, PdfWriter
import os

SOURCE_PDF = "data/raw/kerala_court_fee_act.pdf"
OUTPUT_PDF = "data/raw/kerala_court_fee_schedules.pdf"

# In your original PDF:
# pages 1-32 = main Act
# pages 33-48 = schedules
START_PAGE = 33   # human page number
END_PAGE = 48     # human page number

reader = PdfReader(SOURCE_PDF)
writer = PdfWriter()

for page_num in range(START_PAGE - 1, END_PAGE):  # pypdf uses 0-based index
    writer.add_page(reader.pages[page_num])

os.makedirs("data/raw", exist_ok=True)

with open(OUTPUT_PDF, "wb") as f:
    writer.write(f)

print(f"Created: {OUTPUT_PDF}")
print(f"Pages kept: {START_PAGE} to {END_PAGE}")