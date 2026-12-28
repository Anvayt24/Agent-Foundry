"""Creates shop.db in the current folder, which is the run's own copy of the files."""
import sqlite3

ORDERS = [
    (101, "ana@example.com", "Kettle", 40.00, "2026-06-20"),
    (102, "ana@example.com", "Mug set", 18.50, "2026-04-02"),
    (103, "ana@example.com", "Grinder", 95.00, "2026-06-25"),
    (104, "ben@example.com", "Toaster", 35.00, "2026-05-10"),
    (105, "ben@example.com", "Scale", 22.00, "2026-05-20"),
    (106, "cara@example.com", "Teapot", 30.00, "2026-06-28"),
    (107, "cara@example.com", "Filter papers", 8.25, "2026-06-28"),
    (108, "dev@example.com", "Blender", 60.00, None),
]

db = sqlite3.connect("shop.db")
db.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, email TEXT, item TEXT, price REAL, delivered TEXT)")
db.execute("CREATE TABLE refunds (order_id INTEGER)")
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", ORDERS)
db.execute("INSERT INTO refunds VALUES (106)")
db.commit()
db.close()
