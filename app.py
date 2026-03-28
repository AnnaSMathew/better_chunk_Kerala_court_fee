import io
import json
import textwrap
import streamlit as st
import ollama
# Global ollama client - persistent across reruns
import httpx
_ollama_client = ollama.Client(
    host="http://127.0.0.1:11434",
    timeout=httpx.Timeout(120.0, connect=10.0)
)
import nest_asyncio
nest_asyncio.apply()
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from court_fee_calculator import dispatch_court_fee_algorithm


# =========================================================
# CONFIG
# =========================================================
OLLAMA_MODEL = "llama3.2"
VECTORSTORE_PATH = "vectorstore/kerala_section_index"

KEY_SECTIONS = [
    "Section 22",
    "Section 25",
    "Section 27",
    "Section 29",  # ← new
    "Section 33",  # ← new
    "Section 37",
    "Section 38",  # ← new
    "Section 40",
    "Section 42",
    "Section 50",
]

SECTION_TO_ALGORITHM = {
    "Section 22": "calculate_money_suit_fee",
    "Section 25": "calculate_declaration_fee",
    "Section 27": "calculate_injunction_fee",
    "Section 29": "calculate_possession_fee",       # ← new
    "Section 33": "calculate_mortgage_fee",          # ← new
    "Section 37": "calculate_partition_fee",
    "Section 38": "calculate_joint_possession_fee",  # ← new
    "Section 40": "calculate_cancellation_fee",
    "Section 42": "calculate_specific_performance_fee",
    "Section 50": "calculate_other_suit_fee",
}


# =========================================================
# CACHE
# =========================================================
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"local_files_only": True}
    )


@st.cache_resource
def load_vectorstore():
    embeddings = load_embeddings()
    return FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
@st.cache_resource
def get_ollama_client():
    import httpx
    return ollama.Client(
        host="http://127.0.0.1:11434",
        timeout=httpx.Timeout(120.0, connect=10.0)
    )

# =========================================================
# VECTORSTORE HELPERS
# =========================================================
def get_section_doc(vectorstore, section_name: str):
    results = vectorstore.similarity_search("Kerala Court Fees Act", k=100)

    for doc in results:
        if (doc.metadata.get("section_hint") or "").strip().lower() == section_name.strip().lower():
            return doc

    section_number = section_name.replace("Section", "").strip()
    for doc in results:
        content_start = doc.page_content.strip().lower()
        if content_start.startswith(section_number.lower() + "."):
            return doc

    return None


def get_candidate_section_docs(vectorstore, case_facts: str = ""):
    # Search ONLY within 7 focused sections
    # Much faster and more accurate than searching 200+ chunks
    results = vectorstore.similarity_search(case_facts, k=7)
    return results
    

# =========================================================
# OLLAMA ANALYSIS
# =========================================================
def build_prompt(case_facts: str, candidate_docs):
    section_blocks = []

    for doc in candidate_docs:
        section_hint = doc.metadata.get("section_hint", "")
        heading = doc.metadata.get("heading", "")
        text = doc.page_content

        block = f"""
[{section_hint}]
Heading: {heading}
Text:
{text}
"""
        section_blocks.append(block.strip())

    all_sections_text = "\n\n".join(section_blocks)

    prompt = f"""
You are a legal assistant for Kerala Court Fees classification.

Your job is to classify the suit into the BEST PRIMARY SECTION from this fixed list only:
- Section 22
- Section 25
- Section 27
- Section 29  
- Section 33  
- Section 37
- Section 38  
- Section 40
- Section 42
- Section 50

You must NOT choose based on isolated words.
You must identify the DOMINANT RELIEF actually sought in the case.

Step 1: Identify the dominant relief from one of these:
- money_recovery
- declaration
- injunction
- possession        
- mortgage          
- partition
- joint_possession  
- cancellation
- specific_performance
- other

Step 2: Map dominant relief to section:
- money_recovery       -> Section 22
- declaration          -> Section 25
- injunction           -> Section 27
- possession           -> Section 29  
- mortgage             -> Section 33  
- partition            -> Section 37
- joint_possession     -> Section 38  
- cancellation         -> Section 40
- specific_performance -> Section 42
- other                -> Section 50

CLASSIFICATION RULES:

To identify the correct section, answer these questions in order:

Q1: What is the plaintiff's PRIMARY GOAL?
- Get money / refund / damages / compensation → money_recovery → Section 22
- Get a court declaration of right or title → declaration → Section 25
- Stop defendant from doing something → injunction → Section 27
- Get back possession lost within 6 months under Specific Relief Act → possession → Section 29
- Recover money due on mortgage OR redeem/foreclose mortgage → mortgage → Section 33
- Divide jointly owned property and get separate share → partition → Section 37
- Restore joint possession as co-owner → joint_possession → Section 38
- Cancel a deed or document → cancellation → Section 40
- Force defendant to complete/execute a contract → specific_performance → Section 42
- None of the above → other → Section 50

STRICT BOUNDARIES:
- Section 22 vs 33: if mortgage is involved and plaintiff wants 
  mortgage amount recovered or property sold → Section 33, NOT Section 22
- Section 22 vs 42: money back = Section 22, enforce contract = Section 42
- Section 37 vs 38: separate share = Section 37, joint possession = Section 38
- Section 29 vs 38: sole owner dispossessed = Section 29, co-owner excluded = Section 38
- "partition wall/work" in facts = construction work, NOT legal partition → never Section 37

CONSISTENCY RULES (must follow strictly):
If dominant_relief is money_recovery,    primary_section must be Section 22.
If dominant_relief is declaration,       primary_section must be Section 25.
If dominant_relief is injunction,        primary_section must be Section 27.
If dominant_relief is possession,        primary_section must be Section 29.
If dominant_relief is mortgage,          primary_section must be Section 33.
If dominant_relief is partition,         primary_section must be Section 37.
If dominant_relief is joint_possession,  primary_section must be Section 38.
If dominant_relief is cancellation,      primary_section must be Section 40.
If dominant_relief is specific_performance, primary_section must be Section 42.
If dominant_relief is other,             primary_section must be Section 50.

ALGORITHM MAPPING:
- Section 22 -> calculate_money_suit_fee
- Section 25 -> calculate_declaration_fee
- Section 27 -> calculate_injunction_fee
- Section 29 -> calculate_possession_fee
- Section 33 -> calculate_mortgage_fee
- Section 37 -> calculate_partition_fee
- Section 38 -> calculate_joint_possession_fee
- Section 40 -> calculate_cancellation_fee
- Section 42 -> calculate_specific_performance_fee
- Section 50 -> calculate_other_suit_fee

REQUIRED INPUTS PER SECTION:
- claim_amount              (Section 22)
- market_value              (Section 25, 27)
- market_value              (Section 29)
- amount_claimed            (Section 33)
- share_market_value        (Section 37)
- market_value              (Section 38)
- document_value            (Section 40)
- consideration_amount      (Section 42)
- subject_matter_value      (Section 50)

secondary_sections should NOT include the primary_section.
Leave secondary_sections as empty array [] if no genuine secondary section exists.
CASE FACTS:
{case_facts}

CANDIDATE SECTIONS:
{all_sections_text}

Return STRICT JSON ONLY in this exact format:
{{
  "dominant_relief": "money_recovery",
  "suit_type": ".",
  "primary_section": "Section XX",
  "secondary_sections": ["Section YY"],
  "reason": ".",
  "required_inputs": [".", "."],
  "algorithm": "calculate_xxx",
  "confidence": "high"
}}
"""
    return prompt
def apply_section_overrides(case_facts: str, parsed: dict):
    facts = case_facts.lower()

    # ── Keyword detection ──
    money_words = [
        "refund", "recover", "recovery", "damages", "compensation",
        "amount due", "money due", "pay rs", "pay ₹",
        "refund of advance", "loss", "financial loss"
    ]
    specific_performance_words = [
        "specific performance", "execute the sale deed",
        "execute sale deed", "perform the agreement",
        "enforce the agreement", "complete the contract",
        "direct the defendant to execute"
    ]
    cancellation_words = [
    "cancel the deed",
    "cancellation of deed",
    "cancellation of the deed",
    "cancellation of registered",        # ← add
    "cancellation of sale deed",         # ← add
    "cancellation of the registered",    # ← add
    "cancel document",
    "set aside the deed",
    "set aside the sale deed",           # ← add
    "void the document",
    "void the deed",                     # ← add
    "annul the document",
    "seeking cancellation",              # ← add
    "cancel the registered",  
    ]
    partition_property_words = [
        "partition of property", "partition suit",
        "joint family property", "coparcenary",
        "ancestral property", "separate possession of share",
        "divide the property"
    ]
    injunction_words = [
        "permanent injunction", "temporary injunction",
        "restrain the defendant", "prohibit", "injunction"
    ]
    declaration_words = [
        "declare that", "declaration",
        "declare the plaintiff", "declare title"
    ]
    possession_words = [
        "restoration of possession",
        "section 9 of specific relief act",
        "dispossessed",
        "forcibly evicted",
        "possession within six months"
    ]
    mortgage_words = [
        "mortgage deed", "mortgaged property",
        "mortgage amount", "redemption of mortgage",
        "foreclosure", "secured by mortgage",
        "registered mortgage", "sale of mortgaged property",
        "recovery of mortgage"
    ]
    joint_possession_words = [
        "joint possession",
        "restoration of joint possession",
        "co-owner excluded",
        "joint owner excluded"
    ]

    asks_money = any(w in facts for w in money_words)
    asks_specific_performance = any(w in facts for w in specific_performance_words)
    asks_cancellation = any(w in facts for w in cancellation_words)
    asks_partition = any(w in facts for w in partition_property_words)
    asks_injunction = any(w in facts for w in injunction_words)
    asks_declaration = any(w in facts for w in declaration_words)
    asks_possession = any(w in facts for w in possession_words)
    asks_mortgage = any(w in facts for w in mortgage_words)
    asks_joint_possession = any(w in facts for w in joint_possession_words)

    # ── EARLY EXIT: trust LLaMA if dominant relief is correct ──
   

    # ── Priority order overrides ──
    # 1. Mortgage FIRST — before money check
    if asks_mortgage:
        parsed["primary_section"] = "Section 33"
        parsed["algorithm"] = "calculate_mortgage_fee"
        parsed["reason"] = "Overridden to Section 33 - mortgage suit."

    # 2. Possession
    elif asks_possession:
        parsed["primary_section"] = "Section 29"
        parsed["algorithm"] = "calculate_possession_fee"
        parsed["reason"] = "Overridden to Section 29 - possession suit."

    # 3. Cancellation
    elif asks_cancellation:
        parsed["primary_section"] = "Section 40"
        parsed["algorithm"] = "calculate_cancellation_fee"
        parsed["reason"] = "Overridden to Section 40 - cancellation suit."

    # 4. Partition — only for actual property partition
    elif asks_partition:
        parsed["primary_section"] = "Section 37"
        parsed["algorithm"] = "calculate_partition_fee"
        parsed["reason"] = "Overridden to Section 37 - partition suit."

    # 5. Joint possession
    elif asks_joint_possession and not asks_partition:
        parsed["primary_section"] = "Section 38"
        parsed["algorithm"] = "calculate_joint_possession_fee"
        parsed["reason"] = "Overridden to Section 38 - joint possession suit."

    # 6. Specific performance
    elif asks_specific_performance and not asks_money:
        parsed["primary_section"] = "Section 42"
        parsed["algorithm"] = "calculate_specific_performance_fee"
        parsed["reason"] = "Overridden to Section 42 - specific performance."

    # 7. Money — last because many suits mention money
    elif asks_money and not asks_specific_performance:
        parsed["primary_section"] = "Section 22"
        parsed["algorithm"] = "calculate_money_suit_fee"
        parsed["reason"] = "Overridden to Section 22 - money recovery."

    # 8. Declaration
    elif asks_declaration and not asks_cancellation \
            and not asks_partition and not asks_specific_performance \
            and not asks_money and not asks_mortgage:
        parsed["primary_section"] = "Section 25"
        parsed["algorithm"] = "calculate_declaration_fee"
        parsed["reason"] = "Overridden to Section 25 - declaration suit."

    # 9. Injunction
    elif asks_injunction and not asks_cancellation \
            and not asks_partition and not asks_specific_performance \
            and not asks_money and not asks_mortgage:
        parsed["primary_section"] = "Section 27"
        parsed["algorithm"] = "calculate_injunction_fee"
        parsed["reason"] = "Overridden to Section 27 - injunction suit."

    # ── Final consistency enforcement ──
    section = parsed.get("primary_section", "")
    parsed["algorithm"] = SECTION_TO_ALGORITHM.get(
        section, "calculate_other_suit_fee"
    )

    return parsed

def analyze_case(case_facts: str):
    vectorstore = load_vectorstore()
    candidate_docs = get_candidate_section_docs(vectorstore, case_facts)
    prompt = build_prompt(case_facts, candidate_docs)
    print("\n=== SECTIONS BEING SENT TO LLAMA ===")
    for doc in candidate_docs:
        print(f"Section: {doc.metadata.get('section_hint')}")
    print("=====================================\n")

    # Check prompt size
    print(f"Prompt length: {len(prompt)} characters")

    import requests
    response = requests.post(
        "http://127.0.0.1:11434/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_ctx": 2048  # limit context window
            }
        },
        timeout=300  # increase to 5 minutes
    )
    
    raw_output = response.json()["message"]["content"].strip()
    # rest unchanged...

    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        import re
        match = re.search(r'\{.*\}', raw_output, re.DOTALL)
        if not match:
            raise ValueError(f"Ollama did not return valid JSON.\n\nRaw output:\n{raw_output}")
        parsed = json.loads(match.group(0))

    parsed = apply_section_overrides(case_facts, parsed)

    primary_section = parsed.get("primary_section", "").strip()
    algorithm = parsed.get("algorithm", "").strip()

    if primary_section in SECTION_TO_ALGORITHM:
        expected_algorithm = SECTION_TO_ALGORITHM[primary_section]
        if algorithm != expected_algorithm:
            parsed["algorithm"] = expected_algorithm

    return parsed, raw_output
# =========================================================
# MINIMAL COURT FEE INPUTS (ONLY REQUIRED)
# =========================================================
def render_minimal_fee_inputs(algorithm: str):
    inputs = {}
    st.subheader("Court Fee Inputs")

    if algorithm == "calculate_money_suit_fee":
        inputs["claim_amount"] = st.number_input(
            "Amount Due / Claim Amount (₹)",
            min_value=0.0,
            step=1000.0,
            format="%.2f"
        )

    elif algorithm == "calculate_declaration_fee":
        declaration_type = st.selectbox(
            "Declaration Type",
            [
                "declaration_and_possession",
                "declaration_and_injunction",
                "exclusive_right_case",
                "other_capable_of_valuation",
                "other_not_capable_of_valuation",
            ]
        )
        inputs["declaration_type"] = declaration_type

        if declaration_type in [
            "declaration_and_possession",
            "declaration_and_injunction",
            "other_capable_of_valuation",
        ]:
            inputs["market_value"] = st.number_input(
                "Market Value (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
        else:
            inputs["relief_value"] = st.number_input(
                "Relief Value (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )

    elif algorithm == "calculate_injunction_fee":
        injunction_type = st.selectbox(
            "Injunction Type",
            [
                "immovable_property_title_denied",
                "exclusive_right_case",
                "other",
                "money_sought_to_be_recovered_from_plaintiff",
            ]
        )
        inputs["injunction_type"] = injunction_type

        if injunction_type == "immovable_property_title_denied":
            inputs["market_value"] = st.number_input(
                "Market Value (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
        elif injunction_type == "money_sought_to_be_recovered_from_plaintiff":
            inputs["amount_sought_to_be_recovered"] = st.number_input(
                "Amount Sought To Be Recovered From Plaintiff (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
        else:
            inputs["relief_value"] = st.number_input(
                "Relief Value (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )

    elif algorithm == "calculate_partition_fee":
        possession_status = st.selectbox(
            "Possession Status",
            ["excluded_from_possession", "joint_possession"]
        )
        inputs["possession_status"] = possession_status

        if possession_status == "excluded_from_possession":
            inputs["share_market_value"] = st.number_input(
                "Market Value of Plaintiff's Share (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
        else:
            inputs["court_level"] = st.selectbox(
                "Court Level",
                ["munsiff", "sub court", "district court"]
            )

    elif algorithm == "calculate_cancellation_fee":
        cancellation_scope = st.selectbox(
            "Cancellation Scope",
            ["whole_document", "part_document"]
        )
        inputs["cancellation_scope"] = cancellation_scope

        if cancellation_scope == "whole_document":
            inputs["document_value"] = st.number_input(
                "Document / Deed Value (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
        else:
            inputs["part_value"] = st.number_input(
                "Value of Part Being Cancelled (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )

    elif algorithm == "calculate_specific_performance_fee":
        contract_type = st.selectbox(
            "Contract Type",
            ["sale", "mortgage", "lease", "exchange", "other_market_value", "other_no_market_value"]
        )
        inputs["contract_type"] = contract_type

        if contract_type == "sale":
            inputs["consideration_amount"] = st.number_input(
                "Sale Consideration Amount (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
        elif contract_type == "mortgage":
            inputs["secured_amount"] = st.number_input(
                "Secured Amount (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
        elif contract_type == "lease":
            inputs["fine_or_premium"] = st.number_input(
                "Fine / Premium (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
            inputs["annual_rent"] = st.number_input(
                "Annual Rent (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
        elif contract_type == "exchange":
            inputs["consideration_amount"] = st.number_input(
                "Exchange Consideration / Property Value (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
        elif contract_type == "other_market_value":
            inputs["market_value"] = st.number_input(
                "Market Value (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
        else:
            inputs["court_level"] = st.selectbox(
                "Court Level",
                ["revenue court", "munsiff", "sub court", "district court"]
            )
            inputs["subject_matter_value"] = st.number_input(
                "Subject Matter Value (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )

    elif algorithm == "calculate_other_suit_fee":
        inputs["court_level"] = st.selectbox(
            "Court Level",
            ["revenue court", "munsiff", "sub court", "district court"]
        )
        inputs["subject_matter_value"] = st.number_input(
            "Subject Matter Value (₹)",
            min_value=0.0,
            step=1000.0,
            format="%.2f"
        )
    elif algorithm == "calculate_possession_fee":
        inputs["market_value"] = st.number_input(
            "Market Value of Property (₹)",
            min_value=0.0,
            step=1000.0,
            format="%.2f"
        )

    elif algorithm == "calculate_mortgage_fee":
        mortgage_type = st.selectbox(
            "Mortgage Suit Type",
            [
                "recovery",
                "redemption",
                "foreclosure",
            ]
        )
        inputs["mortgage_type"] = mortgage_type

        if mortgage_type == "redemption":
            inputs["amount_claimed"] = st.number_input(
                "Amount Due on Mortgage as Stated in Plaint (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
            inputs["principal_amount"] = st.number_input(
                "Principal Amount Secured Under Mortgage (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )
        else:
            inputs["amount_claimed"] = st.number_input(
                "Amount Claimed (₹)",
                min_value=0.0,
                step=1000.0,
                format="%.2f"
            )

    elif algorithm == "calculate_joint_possession_fee":
        inputs["market_value"] = st.number_input(
            "Market Value of Plaintiff's Share (₹)",
            min_value=0.0,
            step=1000.0,
            format="%.2f"
        )
    # Only minimal optional fee payment fields
    st.subheader("Optional Payment Details")
    inputs["main_fee_paid"] = st.number_input(
        "Court Fee Already Paid Under Main Section (₹)",
        min_value=0.0,
        step=100.0,
        format="%.2f"
    )

    inputs["apply_section_76"] = st.checkbox(
        "Apply Section 76 / Legal Benefit Fund (if applicable)",
        value=False
    )

    if inputs["apply_section_76"]:
        inputs["section_76_rate_percent"] = st.number_input(
            "Section 76 Rate (%)",
            min_value=0.0,
            value=1.0,
            step=0.1,
            format="%.2f"
        )
        inputs["section_76_paid"] = st.number_input(
            "Court Fee Already Paid Under Section 76 (₹)",
            min_value=0.0,
            step=100.0,
            format="%.2f"
        )

    return inputs


# =========================================================
# SECTION-SPECIFIC DRAFTING FIELDS
# =========================================================
def render_template_fields(primary_section: str):
    st.subheader("Drafting Fields")
    data = {}

    if primary_section == "Section 22":
        data["breach_date"] = st.text_input("Breach Date")
        data["interest_rate"] = st.text_input("Interest Rate (%)")
        data["relief_requested"] = st.text_area("Relief Requested")

    elif primary_section == "Section 37":
        data["property_description"] = st.text_area("Property Description")
        data["plaintiff_share"] = st.text_input("Plaintiff Share")
        data["possession_statement"] = st.text_area("Possession Statement")
        data["relief_requested"] = st.text_area("Relief Requested")

    elif primary_section == "Section 25":
        data["declaratory_relief"] = st.text_area("Declaratory Relief")
        data["relief_requested"] = st.text_area("Relief Requested")

    elif primary_section == "Section 27":
        data["interference_details"] = st.text_area("Interference / Threat Details")
        data["relief_requested"] = st.text_area("Relief Requested")

    elif primary_section == "Section 40":
        data["impugned_document_details"] = st.text_area("Impugned Document / Deed Details")
        data["cancellation_ground"] = st.text_area("Ground for Cancellation")
        data["relief_requested"] = st.text_area("Relief Requested")

    elif primary_section == "Section 42":
        data["agreement_date"] = st.text_input("Agreement Date")
        data["consideration_text"] = st.text_input("Consideration Amount (text for draft)")
        data["breach_details"] = st.text_area("Breach / Refusal Details")
        data["relief_requested"] = st.text_area("Relief Requested")

    else:
        data["relief_requested"] = st.text_area("Relief Requested")

    return data


# =========================================================
# COURT FEE BREAKDOWN TEXT (ONLY FOR DRAFT)
# =========================================================
def build_court_fee_breakdown_text(calc_result):
    breakdown = calc_result.get("breakdown", {})
    if not breakdown:
        return f"Court fee paid under Kerala Court Fees Act: Rs.{calc_result.get('court_fee', 0.0):,.2f}"

    lines = []
    lines.append(f"a) Amount due / valuation basis : Rs. {breakdown.get('amount_due_from_defendant', 0.0):,.2f}")
    lines.append(
        f"b) Court Fee payable under {breakdown.get('main_section', '')} of Kerala Court Fees and Suit Valuation Act : "
        f"Rs. {breakdown.get('main_fee_total', 0.0):,.2f}"
    )
    lines.append(f"c) Court fee paid : Rs. {breakdown.get('main_fee_paid', 0.0):,.2f}")
    lines.append(
        f"d) Balance court fee to be paid under {breakdown.get('main_section', '')} of Kerala Court Fees and Suit Valuation Act : "
        f"Rs. {breakdown.get('main_fee_balance', 0.0):,.2f}"
    )

    if breakdown.get("apply_section_76"):
        lines.append(
            f"e) Court Fee Payable u/s 76 of Kerala Court Fees and Suit Valuation Act : "
            f"Rs. {breakdown.get('section_76_fee_total', 0.0):,.2f}"
        )
        lines.append(f"f) Court fee paid : Rs. {breakdown.get('section_76_fee_paid', 0.0):,.2f}")
        lines.append(
            f"g) Balance court fee to be paid u/s 76 of Kerala Court Fees and Suit Valuation Act : "
            f"Rs. {breakdown.get('section_76_fee_balance', 0.0):,.2f}"
        )

    return "\n".join(lines)


# =========================================================
# PROPER PLAINT TEMPLATES
# =========================================================
def get_template_for_section(section: str):
    if section == "Section 22":
        title = "CIVIL SUIT FOR MONEY RECOVERY / BREACH OF CONTRACT"
    elif section == "Section 37":
        title = "SUIT FOR PARTITION AND SEPARATE POSSESSION"
    elif section == "Section 25":
        title = "SUIT FOR DECLARATION"
    elif section == "Section 27":
        title = "SUIT FOR INJUNCTION"
    elif section == "Section 40":
        title = "SUIT FOR CANCELLATION OF DOCUMENT / DEED"
    elif section == "Section 42":
        title = "SUIT FOR SPECIFIC PERFORMANCE"
    else:
        title = "CIVIL SUIT"

    return f"""BEFORE THE HON’BLE COURT OF {{court_name}}, {{court_location}}

{title}

Plaintiff:
{{plaintiff_name}}, aged about {{plaintiff_age}} years,
Residing at {{plaintiff_address}}

Defendant:
{{defendant_name}}, aged about {{defendant_age}} years,
Residing at {{defendant_address}}

Filed through Counsel:
{{advocate_name}}
Advocate, Enrollment No: {{advocate_enrollment}}
Office: {{advocate_address}}

--------------------------------------------------

1. FACTS OF THE CASE
{{facts_text}}

2. CAUSE OF ACTION
{{cause_of_action_text}}

3. JURISDICTION
This Hon’ble Court has jurisdiction because {{jurisdiction_reason}}.

4. VALUATION & COURT FEE
{{valuation_text}}

{{court_fee_breakdown_text}}

5. RELIEF SOUGHT
{{relief_requested}}

6. VERIFICATION
I, {{plaintiff_name}}, verify that the contents of this plaint are true to my knowledge and belief.

7. LIST OF DOCUMENTS RELIED ON
(Shown in tabular form below)

8. VERIFICATION
I, {plaintiff_name}, verify that the contents of this plaint are true to my knowledge and belief.

Verified at {verification_place}
On {verification_date}

Plaintiff
"""


# =========================================================
# PDF
# =========================================================
def draw_documents_table(c, documents, x, y, page_width=520):
    if not documents:
        return y

    # column widths
    col_widths = [45, 70, 95, 95, 130, 85]
    row_height = 18

    headers = [
        "Sl. No.",
        "Date",
        "Executed to Whom",
        "Executed by Whom",
        "Description of Document",
        "Purpose"
    ]

    def draw_row(row_values, y_pos, header=False):
        x_pos = x
        for idx, value in enumerate(row_values):
            width = col_widths[idx]
            c.rect(x_pos, y_pos - row_height, width, row_height)
            text = str(value) if value is not None else ""
            c.setFont("Helvetica-Bold" if header else "Helvetica", 8)
            c.drawString(x_pos + 2, y_pos - 12, text[:28])
            x_pos += width

    # header
    draw_row(headers, y, header=True)
    y -= row_height

    # rows
    for doc in documents:
        if y < 70:
            c.showPage()
            c.setFont("Helvetica", 10)
            y = 800
            draw_row(headers, y, header=True)
            y -= row_height

        row = [
            doc.get("serial_no", ""),
            doc.get("date", ""),
            doc.get("executed_to", ""),
            doc.get("executed_by", ""),
            doc.get("description", ""),
            doc.get("purpose", ""),
        ]
        draw_row(row, y, header=False)
        y -= row_height

    return y
def generate_pdf_text(plaint_text: str, documents_table=None):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 40

    c.setFont("Helvetica", 10)

    for paragraph in plaint_text.split("\n"):
        wrapped = textwrap.wrap(paragraph, width=95) if paragraph.strip() else [""]
        for line in wrapped:
            if y < 70:
                c.showPage()
                c.setFont("Helvetica", 10)
                y = height - 40
            c.drawString(40, y, line)
            y -= 14

    # Optional documents table
    if documents_table:
        y -= 20
        if y < 120:
            c.showPage()
            y = height - 40

        c.setFont("Helvetica-Bold", 10)
        c.drawString(40, y, "LIST OF DOCUMENTS RELIED ON")
        y -= 20

        y = draw_documents_table(c, documents_table, x=40, y=y)

    c.save()
    buffer.seek(0)
    return buffer


# =========================================================
# HELPERS FOR DRAFT TEXT
# =========================================================
def build_cause_of_action_text(primary_section, drafting_inputs):
    if primary_section == "Section 22":
        breach_date = drafting_inputs.get("breach_date", "")
        return f"The cause of action arose on {breach_date} when the defendant failed to discharge the monetary liability owed to the plaintiff."
    elif primary_section == "Section 42":
        agreement_date = drafting_inputs.get("agreement_date", "")
        return f"The cause of action first arose on {agreement_date} upon execution of the agreement and subsequently on the dates when the defendant failed or refused to perform the contract."
    elif primary_section == "Section 40":
        return "The cause of action arose when the plaintiff became aware of the impugned document / deed and when the defendants attempted to assert rights under the same."
    elif primary_section == "Section 37":
        return "The cause of action arose when the defendants denied or failed to effect partition and separate possession of the plaintiff’s lawful share."
    elif primary_section == "Section 25":
        return "The cause of action arose when the defendants disputed the plaintiff’s legal status / title and thereby necessitated declaratory relief."
    elif primary_section == "Section 27":
        return "The cause of action arose when the defendants threatened interference with the plaintiff’s possession / rights."
    else:
        return "The cause of action arose from the facts stated above."


def build_valuation_text(primary_section, calc_result):
    if primary_section == "Section 22":
        return f"The suit is valued at Rs.{calc_result.get('basis_value', 0.0):,.2f} for the purpose of court fee and jurisdiction."
    elif primary_section == "Section 42":
        return f"The suit is valued under Section 42 on the consideration / subject value of Rs.{calc_result.get('basis_value', 0.0):,.2f}."
    elif primary_section == "Section 40":
        return f"The suit is valued under Section 40 on the value of the impugned document / portion at Rs.{calc_result.get('basis_value', 0.0):,.2f}."
    elif primary_section == "Section 37":
        if calc_result.get("fee_type") == "fixed":
            return f"The suit is valued under {calc_result.get('section', 'Section 37')} and fixed court fee is payable."
        return f"The suit is valued under {calc_result.get('section', 'Section 37')} on the market value of the plaintiff’s share at Rs.{calc_result.get('basis_value', 0.0):,.2f}."
    elif primary_section == "Section 25":
        return f"The suit is valued under Section 25 on the applicable valuation basis of Rs.{calc_result.get('basis_value', 0.0):,.2f}."
    elif primary_section == "Section 27":
        return f"The suit is valued under Section 27 on the applicable valuation basis of Rs.{calc_result.get('basis_value', 0.0):,.2f}."
    else:
        return f"Court fee payable under the applicable provision is Rs.{calc_result.get('court_fee', 0.0):,.2f}."


# =========================================================
# APP
# =========================================================
st.set_page_config(page_title="Legal Drafting + Court Fee App", layout="wide")
st.title("⚖️ Kerala Court Fee Selector + Legal Drafting App")

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "raw_output" not in st.session_state:
    st.session_state.raw_output = ""
if "calc_result" not in st.session_state:
    st.session_state.calc_result = None

st.subheader("Common Drafting Fields")
c1, c2 = st.columns(2)

with c1:
    court_name = st.text_input("Court Name")
    plaintiff_name = st.text_input("Plaintiff Name")
    plaintiff_age = st.text_input("Plaintiff Age")
    plaintiff_address = st.text_area("Plaintiff Address", height=80)
    advocate_name = st.text_input("Advocate Name")
    advocate_enrollment = st.text_input("Advocate Enrollment")

with c2:
    court_location = st.text_input("Court Location")
    defendant_name = st.text_input("Defendant Name")
    defendant_age = st.text_input("Defendant Age")
    defendant_address = st.text_area("Defendant Address", height=80)
    advocate_address = st.text_area("Advocate Address", height=80)
    jurisdiction_reason = st.text_area("Jurisdiction Reason", height=80)

verification_place = st.text_input("Verification Place")
verification_date = st.text_input("Verification Date")
st.subheader("List of Documents Relevant for the Case (Optional)")

num_docs = st.number_input(
    "Number of documents",
    min_value=0,
    max_value=20,
    value=0,
    step=1
)

documents_table = []

for i in range(num_docs):
    st.markdown(f"**Document {i+1}**")
    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)

    with c1:
        serial_no = st.text_input("Serial No.", value=str(i + 1), key=f"doc_serial_{i}")
    with c2:
        doc_date = st.text_input("Date", key=f"doc_date_{i}")
    with c3:
        executed_to = st.text_input("Executed to Whom", key=f"doc_to_{i}")
    with c4:
        executed_by = st.text_input("Executed by Whom", key=f"doc_by_{i}")
    with c5:
        description = st.text_input("Description of Document", key=f"doc_desc_{i}")
    with c6:
        purpose = st.text_input("Purpose", key=f"doc_purpose_{i}")

    documents_table.append({
        "serial_no": serial_no,
        "date": doc_date,
        "executed_to": executed_to,
        "executed_by": executed_by,
        "description": description,
        "purpose": purpose,
    })
st.subheader("Case Facts")
facts_text = st.text_area("Enter full case facts", height=220)

col1, col2 = st.columns(2)

with col1:
    if st.button("Analyze Case"):
        if not facts_text.strip():
            st.error("Please enter case facts.")
        else:
            try:
                with st.spinner("Analyzing with Ollama..."):
                    analysis_result, raw_output = analyze_case(facts_text.strip())
                    st.session_state.analysis_result = analysis_result
                    st.session_state.raw_output = raw_output
                st.success("Analysis complete.")
            except Exception as e:
                st.error(f"Analysis failed: {str(e)}")

with col2:
    if st.button("Clear All"):
        st.session_state.analysis_result = None
        st.session_state.raw_output = ""
        st.session_state.calc_result = None
        st.rerun()

fee_inputs = {}
drafting_inputs = {}

if st.session_state.analysis_result:
    st.subheader("Section Selection Result")
    st.json(st.session_state.analysis_result)

    with st.expander("Raw Ollama Output"):
        st.code(st.session_state.raw_output, language="json")

    primary_section = st.session_state.analysis_result.get("primary_section", "")
    algorithm = st.session_state.analysis_result.get("algorithm", "")

    fee_inputs = render_minimal_fee_inputs(algorithm)
    drafting_inputs = render_template_fields(primary_section)

    if st.button("Calculate Court Fee"):
        try:
            calc_result = dispatch_court_fee_algorithm(algorithm, fee_inputs)
            st.session_state.calc_result = calc_result
            st.success("Court fee calculated.")
        except Exception as e:
            st.error(f"Calculation failed: {str(e)}")

if st.session_state.calc_result:
    st.subheader("Court Fee Calculation Result")
    st.json(st.session_state.calc_result)

    if st.button("Generate Draft PDF"):
        try:
            primary_section = st.session_state.analysis_result.get("primary_section", "Section 50")
            template = get_template_for_section(primary_section)

            calc_result = st.session_state.calc_result

            cause_of_action_text = build_cause_of_action_text(primary_section, drafting_inputs)
            valuation_text = build_valuation_text(primary_section, calc_result)
            court_fee_breakdown_text = build_court_fee_breakdown_text(calc_result)

            context = {
                "court_name": court_name,
                "court_location": court_location,
                "plaintiff_name": plaintiff_name,
                "plaintiff_age": plaintiff_age,
                "plaintiff_address": plaintiff_address,
                "defendant_name": defendant_name,
                "defendant_age": defendant_age,
                "defendant_address": defendant_address,
                "advocate_name": advocate_name,
                "advocate_enrollment": advocate_enrollment,
                "advocate_address": advocate_address,
                "jurisdiction_reason": jurisdiction_reason,
                "verification_place": verification_place,
                "verification_date": verification_date,
                "facts_text": facts_text,
                "cause_of_action_text": cause_of_action_text,
                "valuation_text": valuation_text,
                "court_fee_breakdown_text": court_fee_breakdown_text,
                "relief_requested": drafting_inputs.get("relief_requested", ""),
            }

            plaint_text = template.format(**context)
            pdf_buffer = generate_pdf_text(plaint_text,documents_table=documents_table)

            st.download_button(
                label="📄 Download Draft PDF",
                data=pdf_buffer,
                file_name="draft_plaint.pdf",
                mime="application/pdf"
            )

            st.subheader("Draft Preview")
            st.text_area("Generated Draft Text", plaint_text, height=500)

        except Exception as e:
            st.error(f"PDF generation failed: {str(e)}")
