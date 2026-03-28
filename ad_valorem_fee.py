import math


def ceil_100(value: float) -> int:
    """
    Round up to the next 100 block (or part thereof).
    Example:
        1 -> 1 block
        100 -> 1 block
        101 -> 2 blocks
    """
    return math.ceil(value / 100)


def calculate_article1_ad_valorem_fee(amount: float) -> float:
    """
    Kerala Court-Fees and Suits Valuation Act, 1959
    Schedule I, Article 1 (Ad Valorem Fees)

    Slabs from your PDF:

    (i)  amount <= 100                    => Rs. 4
    (ii) >100 to 15,000                  => Rs. 4 per Rs.100 or part thereof above 100
    (iii) >15,000 to 50,000              => Rs. 8 per Rs.100 or part thereof above 15,000
    (iv) >50,000 to 10,00,000            => Rs.10 per Rs.100 or part thereof above 50,000
    (v)  >10,00,000 to 1,00,00,000       => Rs. 8 per Rs.100 or part thereof above 10,00,000
    (vi) >1,00,00,000                    => Rs. 1 per Rs.100 or part thereof above 1,00,00,000

    IMPORTANT:
    This is incremental slab calculation.
    """

    if amount <= 0:
        return 0.0

    fee = 0.0

    # Slab 1: up to 100
    if amount <= 100:
        return 4.0

    fee = 4.0  # fixed for first 100

    # Slab 2: 100 -> 15,000 @ 4 per 100
    if amount > 100:
        slab_upper = min(amount, 15000)
        slab_amount = slab_upper - 100
        if slab_amount > 0:
            fee += ceil_100(slab_amount) * 4

    # Slab 3: 15,000 -> 50,000 @ 8 per 100
    if amount > 15000:
        slab_upper = min(amount, 50000)
        slab_amount = slab_upper - 15000
        if slab_amount > 0:
            fee += ceil_100(slab_amount) * 8

    # Slab 4: 50,000 -> 10,00,000 @ 10 per 100
    if amount > 50000:
        slab_upper = min(amount, 1000000)
        slab_amount = slab_upper - 50000
        if slab_amount > 0:
            fee += ceil_100(slab_amount) * 10

    # Slab 5: 10,00,000 -> 1,00,00,000 @ 8 per 100
    if amount > 1000000:
        slab_upper = min(amount, 10000000)
        slab_amount = slab_upper - 1000000
        if slab_amount > 0:
            fee += ceil_100(slab_amount) * 8

    # Slab 6: above 1,00,00,000 @ 1 per 100
    if amount > 10000000:
        slab_amount = amount - 10000000
        fee += ceil_100(slab_amount) * 1

    return fee


if __name__ == "__main__":
    test_amounts = [100, 500, 1000, 15000, 50000, 300000, 1000000, 1500000]

    for amt in test_amounts:
        fee = calculate_article1_ad_valorem_fee(amt)
        print(f"Amount: Rs.{amt:,.2f} -> Court Fee: Rs.{fee:,.2f}")