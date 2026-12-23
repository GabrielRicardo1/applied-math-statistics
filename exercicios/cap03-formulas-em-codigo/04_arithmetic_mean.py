# Arithmetic mean: sum of the values divided by how many there are
def arithmetic_mean(values):
    if not values:
        raise ValueError("the mean of an empty list is undefined")
    return sum(values) / len(values)


print(arithmetic_mean([2, 4, 9]))  # 5.0
