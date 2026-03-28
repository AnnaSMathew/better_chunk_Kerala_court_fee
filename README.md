# Kerala Court Fee Selector + Legal Drafting App

## Prerequisites

### 1. Install Python 3.10+
Download from https://python.org

### 2. Install Ollama
Download from https://ollama.com
After installing, run:
ollama pull llama3.2

### 3. Install Dependencies
pip install -r requirements.txt

## Running the App

Make sure Ollama is running, then:
streamlit run app.py

## Project Structure
legal_rag/
├── app.py                        ← main app
├── court_fee_calculator.py       ← fee calculator
├── requirements.txt              
├── README.md                     
├── vectorstore/
│   └── kerala_section_index/
│       ├── index.faiss
│       └── index.pkl
└── data/
    └── raw/
        └── kerala_court_fee_act.pdf