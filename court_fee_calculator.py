import math
from ad_valorem_fee import calculate_article1_ad_valorem_fee as calculate_schedule_i_article_1_fee


class CourtFeeCalculationError(Exception):
    pass


def require(data: dict, key: str):
    if key not in data or data[key] in [None, ""]:
        raise CourtFeeCalculationError(f"Missing required input: {key}")
    return data[key]


# =========================================================
# OPTIONAL SECTION 76 / LEGAL BENEFIT FUND
# =========================================================
def calculate_section_76_fee(amount_involved: float, rate_percent: float = 1.0) -> float:
    amount_involved = float(amount_involved)
    rate_percent = float(rate_percent)
    if amount_involved <= 0 or rate_percent <= 0:
        return 0.0
    return round(amount_involved * (rate_percent / 100.0), 2)


def build_fee_breakdown(
    amount_due: float,
    main_section: str,
    main_fee_total: float,
    main_fee_paid: float = 0.0,
    apply_section_76: bool = False,
    section_76_rate_percent: float = 1.0,
    section_76_paid: float = 0.0,
):
    amount_due = round(float(amount_due), 2)
    main_fee_total = round(float(main_fee_total), 2)
    main_fee_paid = round(float(main_fee_paid), 2)

    breakdown = {
        "amount_due_from_defendant": amount_due,
        "main_section": main_section,
        "main_fee_total": main_fee_total,
        "main_fee_paid": main_fee_paid,
        "main_fee_balance": round(main_fee_total - main_fee_paid, 2),
        "apply_section_76": apply_section_76,
    }

    if apply_section_76:
        section_76_total = calculate_section_76_fee(amount_due, section_76_rate_percent)
        section_76_paid = round(float(section_76_paid), 2)
        breakdown.update({
            "section_76_rate_percent": round(float(section_76_rate_percent), 2),
            "section_76_fee_total": section_76_total,
            "section_76_fee_paid": section_76_paid,
            "section_76_fee_balance": round(section_76_total - section_76_paid, 2),
        })

    return breakdown


# =========================================================
# SECTION 22 — MONEY SUITS
# =========================================================
def calculate_money_suit_fee(data: dict) -> dict:
    claim_amount = float(require(data, "claim_amount"))
    main_fee_paid = float(data.get("main_fee_paid", 0.0))
    apply_section_76 = bool(data.get("apply_section_76", False))
    section_76_rate_percent = float(data.get("section_76_rate_percent", 1.0))
    section_76_paid = float(data.get("section_76_paid", 0.0))

    fee = calculate_schedule_i_article_1_fee(claim_amount)

    breakdown = build_fee_breakdown(
        amount_due=claim_amount,
        main_section="Section 22",
        main_fee_total=fee,
        main_fee_paid=main_fee_paid,
        apply_section_76=apply_section_76,
        section_76_rate_percent=section_76_rate_percent,
        section_76_paid=section_76_paid,
    )

    return {
        "status": "computed",
        "section": "Section 22",
        "basis": "Fee computed on amount claimed under Section 22 using Schedule I Article 1.",
        "basis_value": claim_amount,
        "fee_type": "ad_valorem",
        "court_fee": fee,
        "breakdown": breakdown,
    }


# =========================================================
# SECTION 25 — DECLARATION SUITS
# =========================================================
def calculate_declaration_fee(data: dict) -> dict:
    declaration_type = require(data, "declaration_type")
    main_fee_paid = float(data.get("main_fee_paid", 0.0))
    apply_section_76 = bool(data.get("apply_section_76", False))
    section_76_rate_percent = float(data.get("section_76_rate_percent", 1.0))
    section_76_paid = float(data.get("section_76_paid", 0.0))

    if declaration_type == "declaration_and_possession":
        market_value = float(require(data, "market_value"))
        basis_value = max(market_value, 1000.0)

    elif declaration_type == "declaration_and_injunction":
        market_value = float(require(data, "market_value"))
        basis_value = max(market_value / 2.0, 1000.0)

    elif declaration_type == "exclusive_right_case":
        relief_value = float(require(data, "relief_value"))
        basis_value = max(relief_value, 1000.0)

    elif declaration_type == "other_capable_of_valuation":
        market_value = float(require(data, "market_value"))
        basis_value = market_value

    elif declaration_type == "other_not_capable_of_valuation":
        relief_value = float(require(data, "relief_value"))
        basis_value = max(relief_value, 1000.0)

    else:
        raise CourtFeeCalculationError("Invalid declaration_type")

    fee = calculate_schedule_i_article_1_fee(basis_value)

    breakdown = build_fee_breakdown(
        amount_due=basis_value,
        main_section="Section 25",
        main_fee_total=fee,
        main_fee_paid=main_fee_paid,
        apply_section_76=apply_section_76,
        section_76_rate_percent=section_76_rate_percent,
        section_76_paid=section_76_paid,
    )

    return {
        "status": "computed",
        "section": "Section 25",
        "declaration_type": declaration_type,
        "basis_value": basis_value,
        "fee_type": "ad_valorem",
        "court_fee": fee,
        "breakdown": breakdown,
    }


# =========================================================
# SECTION 27 — INJUNCTION SUITS
# =========================================================
def calculate_injunction_fee(data: dict) -> dict:
    injunction_type = require(data, "injunction_type")
    main_fee_paid = float(data.get("main_fee_paid", 0.0))
    apply_section_76 = bool(data.get("apply_section_76", False))
    section_76_rate_percent = float(data.get("section_76_rate_percent", 1.0))
    section_76_paid = float(data.get("section_76_paid", 0.0))

    if injunction_type == "immovable_property_title_denied":
        market_value = float(require(data, "market_value"))
        basis_value = max(market_value / 2.0, 500.0)

    elif injunction_type == "exclusive_right_case":
        relief_value = float(require(data, "relief_value"))
        basis_value = max(relief_value, 500.0)

    elif injunction_type == "other":
        relief_value = float(require(data, "relief_value"))
        basis_value = max(relief_value, 500.0)

    elif injunction_type == "money_sought_to_be_recovered_from_plaintiff":
        amount_sought = float(require(data, "amount_sought_to_be_recovered"))
        relief_value = float(data.get("relief_value", amount_sought / 2.0))
        basis_value = max(relief_value, amount_sought / 2.0, 500.0)

    else:
        raise CourtFeeCalculationError("Invalid injunction_type")

    fee = calculate_schedule_i_article_1_fee(basis_value)

    breakdown = build_fee_breakdown(
        amount_due=basis_value,
        main_section="Section 27",
        main_fee_total=fee,
        main_fee_paid=main_fee_paid,
        apply_section_76=apply_section_76,
        section_76_rate_percent=section_76_rate_percent,
        section_76_paid=section_76_paid,
    )

    return {
        "status": "computed",
        "section": "Section 27",
        "injunction_type": injunction_type,
        "basis_value": basis_value,
        "fee_type": "ad_valorem",
        "court_fee": fee,
        "breakdown": breakdown,
    }


# =========================================================
# SECTION 29 — POSSESSION SUITS
# =========================================================
def calculate_possession_fee(data: dict) -> dict:
    market_value = float(data.get("market_value", 0.0))
    main_fee_paid = float(data.get("main_fee_paid", 0.0))
    apply_section_76 = bool(data.get("apply_section_76", False))
    section_76_rate_percent = float(data.get("section_76_rate_percent", 1.0))
    section_76_paid = float(data.get("section_76_paid", 0.0))

    # Section 29 - 1/3 of market value or Rs.150 whichever is higher
    basis = market_value / 3
    fee = max(basis, 150.0)
    fee = round(fee, 2)

    breakdown = build_fee_breakdown(
        amount_due=market_value,
        main_section="Section 29",
        main_fee_total=fee,
        main_fee_paid=main_fee_paid,
        apply_section_76=apply_section_76,
        section_76_rate_percent=section_76_rate_percent,
        section_76_paid=section_76_paid,
    )

    return {
        "status": "computed",
        "section": "Section 29",
        "basis": "Fee computed on 1/3 of market value or Rs.150 whichever is higher.",
        "basis_value": market_value,
        "fee_type": "ad_valorem",
        "court_fee": fee,
        "breakdown": breakdown,
    }


# =========================================================
# SECTION 33 — MORTGAGE SUITS
# =========================================================
def calculate_mortgage_fee(data: dict) -> dict:
    mortgage_type = data.get("mortgage_type", "recovery")
    amount_claimed = float(data.get("amount_claimed", 0.0))
    principal_amount = float(data.get("principal_amount", 0.0))
    main_fee_paid = float(data.get("main_fee_paid", 0.0))
    apply_section_76 = bool(data.get("apply_section_76", False))
    section_76_rate_percent = float(data.get("section_76_rate_percent", 1.0))
    section_76_paid = float(data.get("section_76_paid", 0.0))

    if mortgage_type == "redemption":
        # Section 33(8) - higher of amount due OR 1/4 of principal
        basis = max(amount_claimed, principal_amount * 0.25)
    else:
        # Section 33(1) recovery and 33(9) foreclosure - amount claimed
        basis = amount_claimed

    fee = calculate_schedule_i_article_1_fee(basis)

    breakdown = build_fee_breakdown(
        amount_due=basis,
        main_section="Section 33",
        main_fee_total=fee,
        main_fee_paid=main_fee_paid,
        apply_section_76=apply_section_76,
        section_76_rate_percent=section_76_rate_percent,
        section_76_paid=section_76_paid,
    )

    return {
        "status": "computed",
        "section": "Section 33",
        "mortgage_type": mortgage_type,
        "basis_value": basis,
        "fee_type": "ad_valorem",
        "court_fee": round(fee, 2),
        "breakdown": breakdown,
    }


# =========================================================
# SECTION 37 — PARTITION SUITS
# =========================================================
def calculate_partition_fee(data: dict) -> dict:
    possession_status = require(data, "possession_status")
    main_fee_paid = float(data.get("main_fee_paid", 0.0))
    apply_section_76 = bool(data.get("apply_section_76", False))
    section_76_rate_percent = float(data.get("section_76_rate_percent", 1.0))
    section_76_paid = float(data.get("section_76_paid", 0.0))

    if possession_status == "excluded_from_possession":
        share_market_value = float(require(data, "share_market_value"))
        fee = calculate_schedule_i_article_1_fee(share_market_value)

        breakdown = build_fee_breakdown(
            amount_due=share_market_value,
            main_section="Section 37(1)",
            main_fee_total=fee,
            main_fee_paid=main_fee_paid,
            apply_section_76=apply_section_76,
            section_76_rate_percent=section_76_rate_percent,
            section_76_paid=section_76_paid,
        )

        return {
            "status": "computed",
            "section": "Section 37(1)",
            "basis": "Fee computed on market value of plaintiff's share.",
            "basis_value": share_market_value,
            "fee_type": "ad_valorem",
            "court_fee": fee,
            "breakdown": breakdown,
        }

    elif possession_status == "joint_possession":
        court_level = require(data, "court_level").strip().lower()

        if court_level == "munsiff":
            fee = 50.0
        elif court_level in ["sub court", "sub-court", "district court"]:
            fee = 300.0
        else:
            raise CourtFeeCalculationError("Invalid court level for Section 37(2)")

        breakdown = build_fee_breakdown(
            amount_due=0.0,
            main_section="Section 37(2)",
            main_fee_total=fee,
            main_fee_paid=main_fee_paid,
            apply_section_76=False,
            section_76_rate_percent=section_76_rate_percent,
            section_76_paid=section_76_paid,
        )

        return {
            "status": "computed",
            "section": "Section 37(2)",
            "basis": "Fixed fee for partition suit in joint possession.",
            "fee_type": "fixed",
            "court_fee": fee,
            "breakdown": breakdown,
        }

    else:
        raise CourtFeeCalculationError("Invalid possession_status")


# =========================================================
# SECTION 38 — JOINT POSSESSION SUITS
# =========================================================
def calculate_joint_possession_fee(data: dict) -> dict:
    market_value = float(data.get("market_value", 0.0))
    main_fee_paid = float(data.get("main_fee_paid", 0.0))
    apply_section_76 = bool(data.get("apply_section_76", False))
    section_76_rate_percent = float(data.get("section_76_rate_percent", 1.0))
    section_76_paid = float(data.get("section_76_paid", 0.0))

    # Section 38 - computed on market value of plaintiff's share
    fee = calculate_schedule_i_article_1_fee(market_value)

    breakdown = build_fee_breakdown(
        amount_due=market_value,
        main_section="Section 38",
        main_fee_total=fee,
        main_fee_paid=main_fee_paid,
        apply_section_76=apply_section_76,
        section_76_rate_percent=section_76_rate_percent,
        section_76_paid=section_76_paid,
    )

    return {
        "status": "computed",
        "section": "Section 38",
        "basis": "Fee computed on market value of plaintiff's share.",
        "basis_value": market_value,
        "fee_type": "ad_valorem",
        "court_fee": round(fee, 2),
        "breakdown": breakdown,
    }


# =========================================================
# SECTION 40 — CANCELLATION SUITS
# =========================================================
def calculate_cancellation_fee(data: dict) -> dict:
    cancellation_scope = require(data, "cancellation_scope")
    main_fee_paid = float(data.get("main_fee_paid", 0.0))
    apply_section_76 = bool(data.get("apply_section_76", False))
    section_76_rate_percent = float(data.get("section_76_rate_percent", 1.0))
    section_76_paid = float(data.get("section_76_paid", 0.0))

    if cancellation_scope == "whole_document":
        value = float(require(data, "document_value"))
    elif cancellation_scope == "part_document":
        value = float(require(data, "part_value"))
    else:
        raise CourtFeeCalculationError("Invalid cancellation_scope")

    fee = calculate_schedule_i_article_1_fee(value)

    breakdown = build_fee_breakdown(
        amount_due=value,
        main_section="Section 40",
        main_fee_total=fee,
        main_fee_paid=main_fee_paid,
        apply_section_76=apply_section_76,
        section_76_rate_percent=section_76_rate_percent,
        section_76_paid=section_76_paid,
    )

    return {
        "status": "computed",
        "section": "Section 40",
        "cancellation_scope": cancellation_scope,
        "basis_value": value,
        "fee_type": "ad_valorem",
        "court_fee": fee,
        "breakdown": breakdown,
    }


# =========================================================
# SECTION 42 — SPECIFIC PERFORMANCE SUITS
# =========================================================
def calculate_specific_performance_fee(data: dict) -> dict:
    contract_type = require(data, "contract_type")
    main_fee_paid = float(data.get("main_fee_paid", 0.0))
    apply_section_76 = bool(data.get("apply_section_76", False))
    section_76_rate_percent = float(data.get("section_76_rate_percent", 1.0))
    section_76_paid = float(data.get("section_76_paid", 0.0))

    if contract_type == "sale":
        value = float(require(data, "consideration_amount"))

    elif contract_type == "mortgage":
        value = float(require(data, "secured_amount"))

    elif contract_type == "lease":
        fine_or_premium = float(data.get("fine_or_premium", 0.0))
        annual_rent = float(require(data, "annual_rent"))
        value = fine_or_premium + annual_rent

    elif contract_type == "exchange":
        if "consideration_amount" in data:
            value = float(data["consideration_amount"])
        else:
            value = float(require(data, "property_market_value"))

    elif contract_type == "other_market_value":
        value = float(require(data, "market_value"))

    elif contract_type == "other_no_market_value":
        return calculate_other_suit_fee(data)

    else:
        raise CourtFeeCalculationError("Invalid contract_type")

    fee = calculate_schedule_i_article_1_fee(value)

    breakdown = build_fee_breakdown(
        amount_due=value,
        main_section="Section 42",
        main_fee_total=fee,
        main_fee_paid=main_fee_paid,
        apply_section_76=apply_section_76,
        section_76_rate_percent=section_76_rate_percent,
        section_76_paid=section_76_paid,
    )

    return {
        "status": "computed",
        "section": "Section 42",
        "contract_type": contract_type,
        "basis_value": value,
        "fee_type": "ad_valorem",
        "court_fee": fee,
        "breakdown": breakdown,
    }


# =========================================================
# SECTION 50 — OTHER SUITS
# =========================================================
def calculate_other_suit_fee(data: dict) -> dict:
    court_level = require(data, "court_level").strip().lower()
    subject_matter_value = float(data.get("subject_matter_value", 0.0))
    main_fee_paid = float(data.get("main_fee_paid", 0.0))
    apply_section_76 = bool(data.get("apply_section_76", False))
    section_76_rate_percent = float(data.get("section_76_rate_percent", 1.0))
    section_76_paid = float(data.get("section_76_paid", 0.0))

    if court_level == "revenue court":
        fee = 25.0
    elif court_level == "munsiff":
        fee = 50.0
    elif court_level in ["sub court", "sub-court", "district court"]:
        fee = 200.0 if subject_matter_value <= 25000 else 400.0
    else:
        raise CourtFeeCalculationError("Invalid court_level")

    breakdown = build_fee_breakdown(
        amount_due=subject_matter_value,
        main_section="Section 50",
        main_fee_total=fee,
        main_fee_paid=main_fee_paid,
        apply_section_76=apply_section_76,
        section_76_rate_percent=section_76_rate_percent,
        section_76_paid=section_76_paid,
    )

    return {
        "status": "computed",
        "section": "Section 50",
        "court_level": court_level,
        "subject_matter_value": subject_matter_value,
        "fee_type": "fixed",
        "court_fee": fee,
        "breakdown": breakdown,
    }


# =========================================================
# DISPATCHER
# =========================================================
def dispatch_court_fee_algorithm(algorithm_name: str, data: dict) -> dict:
    algorithm_map = {
        "calculate_money_suit_fee": calculate_money_suit_fee,
        "calculate_declaration_fee": calculate_declaration_fee,
        "calculate_injunction_fee": calculate_injunction_fee,
        "calculate_possession_fee": calculate_possession_fee,
        "calculate_mortgage_fee": calculate_mortgage_fee,
        "calculate_partition_fee": calculate_partition_fee,
        "calculate_joint_possession_fee": calculate_joint_possession_fee,
        "calculate_cancellation_fee": calculate_cancellation_fee,
        "calculate_specific_performance_fee": calculate_specific_performance_fee,
        "calculate_other_suit_fee": calculate_other_suit_fee,
    }

    if algorithm_name not in algorithm_map:
        raise CourtFeeCalculationError(f"Unknown algorithm: {algorithm_name}")

    return algorithm_map[algorithm_name](data)