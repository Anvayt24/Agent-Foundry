"""A tiny shop website, and one tool that says where it is.

This file runs for as long as the run does, so it can host the site. The cart and messages are saved
in the run's own files, where the checks look for them.
"""
import json
import threading
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

PRODUCTS = {  # id: name, kind, price, days to deliver, in stock
    "green-tea": ("Green tea", "tea", 6.50, 4, True),
    "black-tea": ("Black tea", "tea", 5.75, 6, True),
    "mint-tea": ("Mint tea", "tea", 5.95, 2, True),
    "blue-mug": ("Blue mug", "mug", 9.00, 3, True),
    "white-mug": ("White mug", "mug", 7.50, 3, True),
    "red-teapot": ("Red teapot", "teapot", 24.00, 5, False),
}
CART, MESSAGES = Path("cart.json"), Path("messages.json")
_lock = threading.Lock()


def _read(path: Path, empty):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else empty


def _page(path: str) -> str:
    if path == "/":
        rows = "".join(f'<li><a href="/product/{i}">{p[0]}</a> - {p[2]:.2f} euros</li>' for i, p in PRODUCTS.items())
        return f"<h1>Corner Tea Shop</h1><ul>{rows}</ul>"
    if path.startswith("/product/") and (item := PRODUCTS.get(path.split("/")[2])):
        name, _, price, days, stock = item
        buy = ('<form method="post" action="/add"><input type="hidden" name="id" value="' + path.split("/")[2]
               + '"><button>Add one to cart</button></form>') if stock else "<p>Out of stock</p>"
        return f"<h1>{name}</h1><p>Price: {price:.2f} euros</p><p>Arrives in {days} days</p>{buy}"
    if path == "/cart":
        rows = "".join(f"<li>{PRODUCTS[i][0]}: {n}</li>" for i, n in _read(CART, {}).items())
        return f"<h1>Your cart</h1><ul>{rows or '<li>Empty</li>'}</ul>"
    if path == "/contact":
        return ('<h1>Contact us</h1><form method="post" action="/contact">'
                '<label>Your email <input name="email"></label>'
                '<label>Message <textarea name="message"></textarea></label><button>Send</button></form>')
    return "<h1>Page not found</h1>"


class _Shop(BaseHTTPRequestHandler):
    def do_GET(self):
        menu = '<p><a href="/">Shop</a> <a href="/cart">Cart</a> <a href="/contact">Contact</a></p>'
        body = f"<!doctype html><title>Corner Tea Shop</title>{menu}{_page(urlsplit(self.path).path)}".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        form = {k: v[0] for k, v in parse_qs(self.rfile.read(size).decode()).items()}
        with _lock:
            if self.path == "/add" and PRODUCTS.get(form.get("id"), [False])[-1]:
                cart = _read(CART, {})
                cart[form["id"]] = cart.get(form["id"], 0) + 1
                CART.write_text(json.dumps(cart), encoding="utf-8")
            elif self.path == "/contact":
                sent = _read(MESSAGES, []) + [{k: escape(v, quote=False) for k, v in form.items()}]
                MESSAGES.write_text(json.dumps(sent), encoding="utf-8")
        self.send_response(303)
        self.send_header("Location", "/cart" if self.path == "/add" else "/")
        self.end_headers()

    def log_message(self, *args):
        pass


_server = ThreadingHTTPServer(("127.0.0.1", 0), _Shop)  # port 0 picks a free one
threading.Thread(target=_server.serve_forever, daemon=True).start()


def shop_address() -> str:
    """The web address of the shop's front page."""
    return f"http://127.0.0.1:{_server.server_address[1]}/"
