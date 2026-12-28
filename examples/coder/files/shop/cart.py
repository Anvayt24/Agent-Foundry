def total(items):
    """items is a list of (price, quantity) pairs."""
    return sum(price * quantity for price, quantity in items)


def with_discount(items, percent):
    """The total after taking `percent` off."""
    return total(items) - percent
