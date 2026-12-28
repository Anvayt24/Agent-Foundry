from shop.cart import total


def receipt(items):
    lines = [f"{quantity} x {price:.2f}" for price, quantity in items]
    return "\n".join(lines + [f"Total: {total(items):.2f}"])
