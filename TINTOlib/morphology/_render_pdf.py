"""The report as A4 pages, drawn with Matplotlib only."""

from __future__ import annotations

import io
import re

from ._blocks import FIELDS, cited, mark, pieces, split_address
from ._practices_text import REFERENCES

_INK, _MUTED, _GRID, _LINK = "#1b1b1a", "#5f5e5a", "#e3e2dc", "#005a91"
_BLUE, _ORANGE, _SHADE = "#0072B2", "#D55E00", "#f6f6f3"


class _Pages:
    """A4 pages written from top to bottom. Every length is in points."""

    WIDTH, HEIGHT, MARGIN, BOTTOM = 595, 842, 54, 56

    def __init__(self, pdf):
        from matplotlib.font_manager import FontProperties

        self.pdf, self.figure, self.number = pdf, None, 0
        self.held = None  # a section title that waits for what follows it
        self.fonts = {
            "text": FontProperties(family="DejaVu Sans"),
            "bold": FontProperties(family="DejaVu Sans", weight="bold"),
            "code": FontProperties(family="DejaVu Sans Mono"),
            "link": FontProperties(family="DejaVu Sans"),
        }
        self.new()

    def new(self):
        from matplotlib.figure import Figure

        held, self.held = self.held, None  # not on the page that is closed
        self.close()
        self.figure = Figure(figsize=(self.WIDTH / 72, self.HEIGHT / 72))
        self.number += 1
        self.y = self.top = self.HEIGHT - self.MARGIN  # top: the y of a page without content
        self.put(self.WIDTH / 2, 30, str(self.number), "text", 8, _MUTED, ha="center")
        if held is not None:  # the title goes with what did not fit
            self._hold(held[0])

    def close(self):
        if self.figure is not None:
            self.flush()
            self.pdf.savefig(self.figure)

    def room(self, height):
        """A new page if ``height`` does not fit in this one."""
        if self.y - height < self.BOTTOM - 0.01 and self.y < self.top:
            self.new()

    def heading(self, title):
        """A section title. It is drawn with what follows it, on the same page, so that it is
        never the last thing of a page."""
        self.flush()
        self.room(90)
        self._hold(title)

    def _hold(self, title):
        """Leave the room of the title and draw nothing yet."""
        first, start = self.y == self.top, self.y
        lines = self.lines([(title, "bold")], 13.5, self.WIDTH - 2 * self.MARGIN)
        self.y -= 14 + len(lines) * 13.5 * 1.45 + 6
        self.held = (title, start)
        if first:
            self.top = self.y

    def flush(self):
        """Draw the title that is waiting, if any, in the room that was left for it."""
        if self.held is None:
            return
        (title, start), self.held = self.held, None
        after, self.y = self.y, start - 14
        self.box(self.MARGIN, self.y, self.WIDTH - 2 * self.MARGIN, 1.4, _INK)
        self.paragraph([(title, "bold")], size=13.5, after=6)
        self.y = after

    def put(self, x, y, string, font, size, color=_INK, ha="left", url=None):
        self.flush()
        properties = self.fonts[font].copy()
        properties.set_size(size)
        # parse_math=False: a "$" in a feature name is a "$"
        self.figure.text(
            x / self.WIDTH, y / self.HEIGHT, string, fontproperties=properties, color=color,
            ha=ha, va="baseline", parse_math=False, url=url,
        )

    def width_of(self, string, font, size):
        from matplotlib.textpath import text_to_path

        properties = self.fonts[font].copy()
        properties.set_size(size)
        return text_to_path.get_text_width_height_descent(string, properties, ismath=False)[0]

    def box(self, x, y, width, height, color):
        from matplotlib.patches import Rectangle

        self.flush()
        self.figure.add_artist(Rectangle(
            (x / self.WIDTH, y / self.HEIGHT), width / self.WIDTH, height / self.HEIGHT,
            transform=self.figure.transFigure, facecolor=color, edgecolor="none", zorder=0,
        ))

    def lines(self, runs, size, width):
        """Wrap ``[(text, font)]`` into lines of ``[(text, font, x)]``; long words are cut."""
        words = []
        for string, font in runs:
            for token in re.findall(r"\s+|\S+", string):
                while self.width_of(token, font, size) > width and len(token) > 1:
                    cut = max(1, int(len(token) * width / self.width_of(token, font, size)) - 1)
                    words.append((token[:cut], font))
                    token = token[cut:]
                words.append((token, font))
        found, line, x = [], [], 0.0
        for token, font in words:
            blank = token.isspace()
            token = " " if blank else token
            advance = (
                self.width_of("x" + token + "x", font, size) - self.width_of("xx", font, size)
            )
            if blank and not line:
                continue
            if x + advance > width and not blank and line:
                found.append(line)
                line, x = [], 0.0
            if line and line[-1][1] == font:
                line[-1] = (line[-1][0] + token, font, line[-1][2])
            else:
                line.append((token, font, x))
            last, last_font, start = line[-1]  # measured again: the sum of words is not exact
            x = start + (
                self.width_of(last + "x", last_font, size) - self.width_of("x", last_font, size)
            )
        return found + ([line] if line else [])

    def paragraph(self, runs, *, size=9.5, color=_INK, left=0, after=6, bar=None, url=None):
        """``url``: the runs in the "link" font open it."""
        lines = self.lines(runs, size, self.WIDTH - 2 * self.MARGIN - left)
        step = size * 1.45
        self.room(min(len(lines), 2) * step)
        for line in lines:
            self.room(step)
            self.y -= step
            if bar:
                self.box(self.MARGIN, self.y - 0.35 * size, 3, step + 0.5, bar)
            for string, font, x in line:
                link = font == "link"
                self.put(
                    self.MARGIN + left + x, self.y, string, font, size,
                    _LINK if link else color, url=url if link else None,
                )
        self.space(after, bar)

    def space(self, height, bar=None):
        height = min(height, max(0, self.y - self.BOTTOM))
        if bar and height:
            self.box(self.MARGIN, self.y - height - 3.5, 3, height + 0.5, bar)
        self.y -= height

    def code(self, source, *, left=0, bar=None):
        size, step = 7.6, 11
        width = self.WIDTH - 2 * self.MARGIN - left - 14
        columns = max(20, int(width / self.width_of("0" * 10, "code", size) * 10))
        lines = []
        for line in source.split("\n"):  # what does not fit goes on below, with an indent
            comment = line.lstrip().startswith("#")
            indent = " " * (len(line) - len(line.lstrip())) + ("#   " if comment else "    ")
            while len(line) > columns:
                cut = line.rfind(" ", len(indent) + 1, columns)
                cut = columns if cut < 0 else cut
                lines.append(line[:cut])
                line = indent + line[cut:].lstrip()
            lines.append(line)
        self.room(min(len(lines), 30) * step + 12)
        for line in lines:
            self.room(step + 4)
            self.y -= step
            self.box(
                self.MARGIN + left, self.y - 4, self.WIDTH - 2 * self.MARGIN - left,
                step + 0.5, _SHADE,
            )
            if bar:
                self.box(self.MARGIN, self.y - 4, 3, step + 0.5, bar)
            self.put(self.MARGIN + left + 7, self.y, line, "code", size)
        self.space(9, bar)

    def grid(self, head, rows, size=8.2):
        """Columns as wide as their content; the widest one takes what is left and wraps."""
        total, gap = self.WIDTH - 2 * self.MARGIN, 12
        plain = [["".join(t for t, _ in pieces(cell)) for cell in row] for row in (head, *rows)]
        wide = [
            max(self.width_of(row[k], "bold", size) for row in plain) + gap
            for k in range(len(head))
        ]
        widest = wide.index(max(wide))
        wide[widest] = max(60, min(wide[widest], total - (sum(wide) - wide[widest])))
        for number, row in enumerate(plain):
            font = "bold" if number == 0 else "text"
            cells = [
                self.lines([(cell, font)], size, wide[k] - gap + 1) for k, cell in enumerate(row)
            ]
            height = max(map(len, cells)) * size * 1.4 + 6
            self.room(height)
            x = self.MARGIN
            for k, lines in enumerate(cells):
                for n, line in enumerate(lines):
                    self.put(
                        x, self.y - (n + 1) * size * 1.4, "".join(t for t, _, _ in line),
                        font, size, _MUTED if number == 0 else _INK,
                    )
                x += wide[k]
            self.y -= height
            self.box(self.MARGIN, self.y, min(total, sum(wide)), 0.7, _GRID)
        self.space(8)

    def picture(self, data, most=285, after=60, least=1.0, below=0):
        """A PNG figure, centered. With ``least`` below 1, a figure that does not fit here
        with the ``below`` points of its caption shrinks to fit, down to that part of its
        size."""
        from matplotlib.image import imread

        image = imread(io.BytesIO(data), format="png")
        height, width = image.shape[:2]
        scale = min((self.WIDTH - 2 * self.MARGIN) / width, most / height)
        width, height = width * scale, height * scale
        if least < 1:
            free = self.y - self.BOTTOM - below - 4
            if least * height <= free < height:
                width, height = width * free / height, free
            after = below + 4
        self.room(height + after)
        self.flush()
        self.y -= height
        axes = self.figure.add_axes([
            (self.WIDTH - width) / 2 / self.WIDTH, self.y / self.HEIGHT,
            width / self.WIDTH, height / self.HEIGHT,
        ])
        axes.imshow(image, aspect="auto", interpolation="none")
        axes.axis("off")
        self.y -= 4


def _runs(text, font="text"):
    return [(part, "code" if code else font) for part, code in pieces(str(text))]


def _note(page, note, numbers):
    bar = _ORANGE if note["section"] == "problem" else _BLUE
    page.room(120)
    page.paragraph(
        _runs(note["title"], "bold") + [(f"   {note['id']}", "text")], size=11, left=14,
        bar=bar, after=4,
    )
    for column, label in FIELDS:
        value = note[column]
        if value and label is None:
            page.code(value, left=14, bar=bar)
        elif value:
            extra = mark(note["keys"], numbers) if column == "published" else ""
            page.paragraph(
                [(label + ". ", "bold")] + _runs(value) + [(extra, "text")], left=14, bar=bar,
                after=5, color=_MUTED if column == "limits" else _INK,
            )
    page.y -= 12


def _block(page, kind, rest, numbers):
    if kind == "title":
        page.paragraph([(rest[0], "bold")], size=20, after=2)
        page.paragraph(_runs(rest[1]), color=_MUTED, after=12)
    elif kind == "heading":
        page.heading(rest[0])
    elif kind == "text":
        page.paragraph(
            _runs(rest[0]) + [(mark(rest[1], numbers), "text")],
            after=rest[2] if len(rest) > 2 else 6,
        )
    elif kind == "tiles" and rest[0]:
        each = (page.WIDTH - 2 * page.MARGIN) / len(rest[0])
        page.y -= 6
        page.room(62)
        for k, (big, small, look) in enumerate(rest[0]):
            x = page.MARGIN + k * each
            page.box(x, page.y - 4, each - 6, 3, _ORANGE if look else _BLUE)
            page.put(x, page.y - 22, big, "bold", 12)
            for n, line in enumerate(page.lines([(small, "text")], 7.5, each - 10)):
                page.put(
                    x, page.y - 35 - 10 * n, "".join(t for t, _, _ in line), "text", 7.5, _MUTED
                )
        page.y -= 66
    elif kind == "figure":
        images, title, shows, why = rest
        caption = (
            _runs(title, "bold") + [(" ", "text")] + _runs(shows)
            + [(" Why it matters. ", "bold")] + _runs(why)
        )
        for number, (name, data) in enumerate(images, start=1):
            if name != "pixels":
                page.picture(data)
                continue
            below = 0  # the caption goes under the last figure of the block
            if number == len(images):
                lines = page.lines(caption, 8.8, page.WIDTH - 2 * page.MARGIN)
                below = len(lines) * 8.8 * 1.45
            page.picture(data, most=450, least=0.7, below=below)
        page.paragraph(caption, size=8.8, after=14)
    elif kind == "table":
        for head, text, keys in rest[0]:
            page.paragraph(
                _runs(head + ". ", "bold") + _runs(text) + [(mark(keys, numbers), "text")]
            )
    elif kind == "grid":
        title, head, rows, after = rest
        page.room(60 + 24 * len(rows))
        page.paragraph([(title, "bold")], size=11, after=4)
        page.grid(head, rows)
        for text in after:
            page.paragraph(_runs(text), size=9)
        page.space(6)
    elif kind == "code":
        page.code(rest[0])
    elif kind == "note":
        _note(page, rest[0], numbers)
    elif kind == "links":
        for label, address in rest[0]:
            page.paragraph([(label + ": ", "bold"), (address, "link")], url=address, after=4)
    elif kind == "references":
        for key, number in numbers.items():
            text, address = split_address(REFERENCES[key][1])
            page.paragraph(
                [(f"{number}. {text}", "text"), (address or "", "link")], size=8.5, after=4,
                url=address,
            )


def render(blocks):
    """The PDF as bytes. The settings of Matplotlib are restored at the end."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_pdf import PdfPages

    numbers, out = cited(blocks), io.BytesIO()
    settings = {"pdf.fonttype": 42, "font.family": "DejaVu Sans", "text.usetex": False}
    with rc_context(settings), PdfPages(out) as pdf:
        page = _Pages(pdf)
        for kind, *rest in blocks:
            _block(page, kind, rest, numbers)
        page.close()
        pdf.infodict().update(Title=blocks[0][1], Creator="TINTOlib")
    return out.getvalue()
