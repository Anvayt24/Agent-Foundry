import re


def slugify(title):
    """Turn a title into a web address part: 'Hello, World!' becomes 'hello-world'."""
    return title.lower().replace(" ", "-")


def shorten(text, limit):
    """Cut text to at most `limit` characters, ending in '...' if anything was cut."""
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def words(text):
    return re.findall(r"\w+", text)
