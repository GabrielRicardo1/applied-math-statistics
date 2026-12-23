# Compound interest: M = C * (1 + r)^t, with r as a decimal (5% = 0.05)
def compound_interest(capital, rate, years):
    return capital * (1 + rate) ** years


print(round(compound_interest(1000, 0.10, 3), 2))  # 1331.0
