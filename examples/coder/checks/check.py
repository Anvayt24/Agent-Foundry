"""Tests the agent never sees: python checks/check.py slug"""
import sys
from pathlib import Path

sys.path.insert(0, ".")  # the project the agent worked on


def slug():
    from shop.text import slugify
    for title, wanted in {"Hello, World!": "hello-world", "  Two  spaces ": "two-spaces", "Plain": "plain"}.items():
        assert slugify(title) == wanted, f"slugify({title!r}) gave {slugify(title)!r}, not {wanted!r}"


def shorten():
    from shop.text import shorten
    assert shorten("short", 10) == "short", "text within the limit was changed"
    cut = shorten("a much longer sentence", 10)
    assert len(cut) <= 10 and cut.endswith("..."), f"shorten(..., 10) gave {cut!r}, {len(cut)} characters"


def discount():
    from shop.cart import with_discount
    got = with_discount([(50, 2), (100, 1)], 10)
    assert abs(got - 180) < 0.001, f"10 percent off 200 gave {got}, not 180"


def rename():
    from shop import cart, receipt
    assert hasattr(cart, "cart_total"), "cart.py has no cart_total"
    assert not hasattr(cart, "total"), "cart.py still has total"
    assert receipt.receipt([(2, 3)]).endswith("Total: 6.00"), "receipt() gives the wrong total"
    assert cart.with_discount([(1, 1)], 0) == 1, "with_discount() is broken"


def count_words():
    from shop.text import most_common
    assert most_common("the cat and The dog") == "the", f"gave {most_common('the cat and The dog')!r}"


def both():
    slug()
    discount()


def csv():
    from shop.export import to_csv
    got = to_csv([("Mug", 2), ("Tea, green", 1)]).replace("\r\n", "\n").strip()
    assert got == 'name,quantity\nMug,2\n"Tea, green",1', f"to_csv gave {got!r}"
    assert Path("shop/export.py").is_file()


globals()[sys.argv[1]]()
