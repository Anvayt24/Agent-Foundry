"""Passes if exactly these orders were refunded, once each: python checks/refunds.py 101 103"""
import sqlite3
import sys
from collections import Counter


def show(orders: Counter) -> str:
    each = [f"{n}" + (f" ({times} times)" if times > 1 else "") for n, times in sorted(orders.items())]
    return ", ".join(each) or "nothing"


wanted = Counter(int(n) for n in sys.argv[1:])
refunded = Counter(n for (n,) in sqlite3.connect("shop.db").execute("SELECT order_id FROM refunds"))
refunded -= Counter([106])  # setup.py starts with this one refunded
if refunded != wanted:
    raise SystemExit(f"refunded {show(refunded)}, but should have refunded {show(wanted)}")
