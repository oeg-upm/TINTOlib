"""The report as Markdown, with its figures in a folder next to it."""

from __future__ import annotations

import re
from urllib.parse import quote

from ._blocks import FIELDS, cited, mark, pieces, split_address
from ._practices_text import REFERENCES


def _plain(text):
    # "&" first: a name such as "&amp;" would be shown as "&".
    return re.sub(r"([\\*_<>\[\]#|`])", r"\\\1", text.replace("&", "&amp;"))


def _text(value):
    text = " ".join(str(value).split("\n"))  # a name with a line break would open a block
    return "".join(f"`{part}`" if code else _plain(part) for part, code in pieces(text))


def _fenced(source):
    fence = "```"
    while fence in source:  # a name in the code cannot close the block
        fence += "`"
    return f"{fence}python\n{source}\n{fence}"


def _mark(keys, numbers):
    return mark(keys, numbers).replace("[", r"\[").replace("]", r"\]")


def _note(note, numbers):
    out = [f"### {_text(note['title'])} ({note['id']})"]
    for column, label in FIELDS:
        value = note[column]
        if value and label is None:
            out.append(_fenced(value))
        elif value:
            extra = _mark(note["keys"], numbers) if column == "published" else ""
            out.append(f"**{label}.** {_text(value)}{extra}")
    return "\n\n".join(out)


def render(blocks, folder):
    """``(text, {file name: PNG bytes})``; ``folder``: the name of the folder of the figures."""
    numbers, out, figures = cited(blocks), [], {}
    for kind, *rest in blocks:
        if kind == "title":
            out.append(f"# {_text(rest[0])}\n\n{_text(rest[1])}")
        elif kind == "heading":
            out.append(f"## {_text(rest[0])}")
        elif kind == "text":
            out.append(_text(rest[0]) + _mark(rest[1], numbers))
        elif kind == "tiles":
            out.append("| Result | |\n| --- | --- |\n" + "\n".join(
                f"| **{_text(big)}** | {_text(small)}{' (look at it)' if look else ''} |"
                for big, small, look in rest[0]
            ))
        elif kind == "figure":
            images, title, shows, why = rest
            for name, data in images:
                figures[f"{name}.png"] = data
                out.append(f"![{_text(title)}]({quote(folder)}/{name}.png)")
            out.append(f"**{_text(title)}** {_text(shows)} **Why it matters.** {_text(why)}")
        elif kind == "table":
            out.append("| | |\n| --- | --- |\n" + "\n".join(
                f"| **{_text(head)}** | {_text(text)}{_mark(keys, numbers)} |"
                for head, text, keys in rest[0]
            ))
        elif kind == "grid":
            title, head, rows, after = rest
            lines = ["| " + " | ".join(_text(c) for c in head) + " |", "|" + " --- |" * len(head)]
            lines += ["| " + " | ".join(_text(c) for c in row) + " |" for row in rows]
            out.append(f"### {_text(title)}\n\n" + "\n".join(lines))
            out.extend(_text(text) for text in after)
        elif kind == "code":
            out.append(_fenced(rest[0]))
        elif kind == "note":
            out.append(_note(rest[0], numbers))
        elif kind == "links":
            out.append("\n".join(f"- **{_text(label)}:** <{address}>" for label, address in rest[0]))
        elif kind == "references":
            lines = []
            for key, number in numbers.items():
                text, address = split_address(REFERENCES[key][1])
                lines.append(f"{number}. {_text(text)}" + (f"<{address}>" if address else ""))
            out.append("\n".join(lines))
    return "\n\n".join(out) + "\n", figures
