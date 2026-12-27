"""What the writers of the report share.

The report is a list of blocks, each a tuple whose first item is its kind:

- ``("title", title, subtitle)``, ``("heading", text)``, ``("code", source)``
- ``("text", text, keys)``: a paragraph and the references that it cites; a fourth item,
  if any, is the space after it in the PDF, in points
- ``("tiles", [(big, small, attention)])``
- ``("figure", [(name, PNG bytes)], title, shows, why)``, ``("no_figures", sentence)``
- ``("grid", title, header, rows, paragraphs)``: a table with columns
- ``("table", [(head, text, keys)])``, ``("note", dict)``, ``("links", [(label, address)])``
- ``("references",)``: those cited, numbered by first appearance
"""

from __future__ import annotations

import re

FIELDS = (  # of a note, in order: (column, label); a None label marks code
    ("problem", "What happens"), ("how_it_happens", "How it happens"),
    ("why_it_matters", "Why it matters"), ("what_to_do", "What to do"), ("code", None),
    ("why_it_helps", "Why it helps"), ("how_to_check", "How to check it"), ("check_code", None),
    ("published", "What has been published"), ("limits", "Limits"),
)


def cited(blocks):
    """``{reference key: number}``, in the order in which they are first cited."""
    order = []

    def add(keys):
        order.extend(key for key in keys if key not in order)

    for block in blocks:
        if block[0] == "text":
            add(block[2])
        elif block[0] == "table":
            for _, _, keys in block[1]:
                add(keys)
        elif block[0] == "note":
            add(block[1]["keys"])
    return {key: number for number, key in enumerate(order, start=1)}


def mark(keys, numbers):
    return f" [{', '.join(map(str, sorted(numbers[key] for key in keys)))}]" if keys else ""


def split_address(text):
    """``(text, address)``: the address at the end of a reference, or None."""
    found = re.search(r"https?://\S+$", text)
    return (text[:found.start()], found.group()) if found else (text, None)


def pieces(text):
    """``[(text, is code)]``: what is between backticks is code."""
    parts = text.split("`")
    if len(parts) % 2 == 0:  # an unpaired backtick, from a feature name: nothing is code
        return [(text, False)]
    return [(part, bool(k % 2)) for k, part in enumerate(parts) if part]


def is_number(cell):
    return bool(re.match(r"^-?[\d.,x%]+$|^-$", cell))
