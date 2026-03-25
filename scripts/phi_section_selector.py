import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# ---------------------------
# 1. Load embeddings + FAISS
# ---------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.load_local(
    "vectorstore/legal_index",
    embeddings,
    allow_dangerous_deserialization=True
)


# ---------------------------
# 2. Load Phi model
# ---------------------------
MODEL_NAME = "microsoft/Phi-3.5-mini-instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True
)


# ---------------------------
# 3. Helper: retrieve context
# ---------------------------
def retrieve_context(query: str, k: int = 4) -> str:
    results = vectorstore.similarity_search(query, k=k)

    formatted_chunks = []
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "unknown_source")
        page = doc.metadata.get("page_label", doc.metadata.get("page", "unknown_page"))

        formatted_chunks.append(
            f"[Chunk {i}]\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Text:\n{doc.page_content}"
        )

    return "\n\n".join(formatted_chunks)


# ---------------------------
# 4. Helper: ask Phi
# ---------------------------
def run_phi(case_facts: str, context: str) -> str:
    system_prompt = """
You are a legal classification assistant for the Kerala Court Fees and Suits Valuation Act.

Your task is NOT to calculate the court fee yet.

Your task is to:
1. identify the likely suit type,
2. identify the applicable section from the retrieved context,
3. explain why that section applies,
4. identify the inputs required for calculation,
5. choose the algorithm name to be used next.

Rules:
- Use ONLY the retrieved context.
- Do NOT invent section numbers.
- If the context is insufficient, say that clearly.
- Prefer Kerala Court Fees Act provisions over Indian Contract Act provisions for court-fee selection.
- Output STRICT JSON only.
- If more than one section may apply, mention the most likely one and explain uncertainty.

Return JSON in exactly this shape:
{
  "suit_type": "",
  "applicable_section": "",
  "reason": "",
  "required_inputs": [],
  "algorithm": "",
  "confidence": ""
}
""".strip()

    user_prompt = f"""
Case facts:
{case_facts}

Retrieved legal context:
{context}
""".strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        do_sample=False,
        temperature=0.0
    )

    generated = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    return generated.strip()


# ---------------------------
# 5. Main test
# ---------------------------
if __name__ == "__main__":
    case_facts = """
Plaintiff and defendant are siblings who jointly inherited family property. 
The plaintiff claims a 1/3 share in the property and seeks partition and separate possession of his share.

""".strip()

    query = f"Kerala court fee section for this case: {case_facts}"
    context = retrieve_context(query, k=4)

    print("\n========== RETRIEVED CONTEXT ==========\n")
    print(context[:4000])

    result = run_phi(case_facts, context)

    print("\n========== PHI OUTPUT ==========\n")
    print(result)