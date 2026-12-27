"""``MorphologyReport.to_text``: the blocks of the document as ASCII text, without figures."""

from __future__ import annotations

import textwrap

from TINTOlib.utils.image_io import _int

from ._blocks import FIELDS, cited, mark, split_address
from ._document import build, not_checked
from ._practices_text import REFERENCES

_CODE = " " * 8  # code and addresses: neither wrapped nor cut
_DESCRIPTION = 30  # a column with longer cells is written under its table


def _ascii(value):
    return str(value).encode("ascii", "backslashreplace").decode("ascii")


def _wrap(paragraph, width, first="", rest=None):
    return textwrap.fill(
        _ascii(paragraph), width, initial_indent=first,
        subsequent_indent=" " * len(first) if rest is None else rest,
        break_on_hyphens=False,
    )


def _code(source):
    return "\n".join(_CODE + line if line else "" for line in _ascii(source).split("\n"))


def _grid(head, rows, width):
    """Aligned columns; a long description goes under them; one line per row if too wide."""
    head = [_ascii(cell) for cell in head]
    rows = [[_ascii(cell) for cell in row] for row in rows]
    long = [k for k in range(len(head)) if any(len(row[k]) > _DESCRIPTION for row in rows)]
    kept = [k for k in range(len(head)) if k not in long]
    sizes = {k: max(len(row[k]) for row in (head, *rows)) for k in kept}
    lines = []
    if sum(sizes.values()) + 2 * (len(kept) - 1) <= width:
        for row in (head, *rows):
            lines.append("  ".join(row[k].ljust(sizes[k]) for k in kept).rstrip())
    else:
        for row in rows:
            rest = ", ".join(f"{head[k]} {row[k]}" for k in kept[1:])
            lines.append(_wrap(f"{row[kept[0]]}: {rest}", width, "", "    "))
    for k in long:
        written = []
        for row in rows:  # the column before the description names it
            line = f"{row[k - 1]}: {row[k]}"
            if line not in written:
                written.append(line)
        lines.append("")
        lines.extend(_wrap(line, width, "", "    ") for line in written)
    return "\n".join(lines)


def _note(note, numbers, width):
    lines = [_wrap(f"{note['title'].upper()} ({note['id']})", width, "", "    ")]
    for column, label in FIELDS:
        value = note[column]
        if not value:
            continue
        if label is None:
            lines.extend(["", _code(value), ""])
            continue
        extra = mark(note["keys"], numbers) if column == "published" else ""
        lines.append(_wrap(f"{label}. {value}{extra}", width, "    "))
    return "\n".join(lines).rstrip()


def render(blocks, width):
    """The text of the blocks, with paragraphs of at most ``width`` columns."""
    numbers = cited(blocks)
    out = []
    for kind, *rest in blocks:
        if kind == "title":
            out.append(f"{_wrap(rest[0].upper(), width)}\n{_wrap(rest[1], width)}")
        elif kind == "heading":
            line = _wrap(rest[0].upper(), width)
            out.append(f"\n{line}\n{'-' * min(width, len(line))}")
        elif kind == "tiles":
            out.append("\n".join(
                _wrap(small + ("  (look at it)" if look else ""), width, "  " + big.ljust(14) + " ")
                for big, small, look in rest[0]
            ))
        elif kind == "text":
            out.append(_wrap(rest[0] + mark(rest[1], numbers), width))
        elif kind == "no_figures":
            out.append(_wrap(rest[0], width))
        elif kind == "grid":
            title, head, rows, after = rest
            out.append(_wrap(title, width) + "\n" + _grid(head, rows, width))
            out.extend(_wrap(text, width) for text in after)
        elif kind == "table":
            out.append("\n".join(
                _wrap(f"{head}. {text}{mark(keys, numbers)}", width, "", "    ")
                for head, text, keys in rest[0]
            ))
        elif kind == "code":
            out.append(_code(rest[0]))
        elif kind == "note":
            out.append(_note(rest[0], numbers, width))
        elif kind == "links":
            out.append("\n".join(
                _wrap(f"{label}:", width, "- ", "  ") + "\n" + _CODE + address
                for label, address in rest[0]
            ))
        elif kind == "references":
            lines = []
            for key, number in numbers.items():
                text, address = split_address(REFERENCES[key][1])
                lines.append(_wrap(f"[{number}] {text.strip()}", width, "", "    "))
                if address:
                    lines.append(_CODE + address)
            out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


def to_text(report, *, width=88, detail="full"):
    """See :meth:`MorphologyReport.to_text`."""
    width = _int(width, "width", 40)
    return render(build(report, detail=detail), width)
