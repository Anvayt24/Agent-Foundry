"""Passes if the cart holds exactly this: python checks/cart.py blue-mug=2"""
import json
import sys
from pathlib import Path

wanted = {name: int(n) for name, n in (arg.split("=") for arg in sys.argv[1:])}
cart = json.loads(Path("cart.json").read_text(encoding="utf-8")) if Path("cart.json").exists() else {}
if cart != wanted:
    raise SystemExit(f"the cart has {cart or 'nothing'}, but should have {wanted or 'nothing'}")
