"""The report as one HTML file: the figures inside, no script and nothing loaded from outside."""

from __future__ import annotations

import base64
import html

from ._blocks import FIELDS, cited, is_number, mark, pieces, split_address
from ._practices_text import REFERENCES

_STYLE = """:root{color-scheme:light}
body{font:16px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif;color:#1b1b1a;background:#fff;max-width:920px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:29px;margin:0}h2{font-size:21px;margin:46px 0 12px;padding-top:14px;border-top:2px solid #1b1b1a}
h3{font-size:17px;margin:0 0 10px;display:flex;justify-content:space-between;gap:16px}h3 small{font-weight:400;color:#5f5e5a;font-size:12px}
p{margin:9px 0}.sub{color:#5f5e5a;margin:4px 0 20px}.label{font-weight:650}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin:22px 0}
.tile{border:1px solid #e3e2dc;border-top:4px solid #0072B2;padding:10px 12px}.tile.look{border-top-color:#D55E00}
.tile b{display:block;font-size:22px}.tile span{font-size:13px;color:#5f5e5a}
figure{margin:30px 0}figure img{display:block;margin:auto;max-width:100%;max-height:560px}
figcaption{margin-top:10px;font-size:15px;color:#3a3936}figcaption b{color:#1b1b1a}
article{border:1px solid #e3e2dc;border-left:5px solid #D55E00;padding:16px 18px;margin:18px 0}article.worth_knowing,article.always{border-left-color:#0072B2}
pre{background:#f6f6f3;padding:12px 14px;overflow-x:auto;font:13px/1.5 ui-monospace,Menlo,Consolas,monospace}code{background:#f1f1ee;padding:1px 4px;font-size:.92em}pre code{padding:0;background:none}
.limits{color:#5f5e5a;font-size:14.5px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #e3e2dc;padding:8px;text-align:left;vertical-align:top}th{width:30%}table.grid{font-size:14.5px;margin:10px 0 14px}.grid th{width:auto;color:#5f5e5a;font-weight:600}.grid td.number{font-variant-numeric:tabular-nums;white-space:nowrap}a{color:#005a91}li{margin:7px 0;font-size:14.5px;overflow-wrap:anywhere}
@media print{body{max-width:none;padding:0}article,figure,pre{break-inside:avoid}pre{white-space:pre-wrap}}"""


def _text(value):
    return "".join(
        f"<code>{html.escape(part)}</code>" if code else html.escape(part)
        for part, code in pieces(str(value))
    )


def _link(address):
    return f'<a href="{html.escape(address, quote=True)}">{html.escape(address)}</a>'


def _cell(value):
    css = ' class="number"' if is_number(value) else ""
    return f"<td{css}>{_text(value)}</td>"


def _note(note, numbers):
    out = [
        f'<article class="{note["section"]}"><h3>{_text(note["title"])}'
        f"<small>{note['id']}</small></h3>"
    ]
    for column, label in FIELDS:
        value = note[column]
        if not value:
            continue
        if label is None:
            out.append(f"<pre><code>{html.escape(value)}</code></pre>")
            continue
        extra = mark(note["keys"], numbers) if column == "published" else ""
        css = ' class="limits"' if column == "limits" else ""
        out.append(f'<p{css}><span class="label">{label}.</span> {_text(value)}{extra}</p>')
    out.append("</article>")
    return "\n".join(out)


def render(blocks):
    """The whole page as a str."""
    numbers, out = cited(blocks), []
    for kind, *rest in blocks:
        if kind == "title":
            out.append(f'<h1>{html.escape(rest[0])}</h1><p class="sub">{html.escape(rest[1])}</p>')
        elif kind == "heading":
            out.append(f"<h2>{html.escape(rest[0])}</h2>")
        elif kind == "text":
            out.append(f"<p>{_text(rest[0])}{mark(rest[1], numbers)}</p>")
        elif kind == "tiles":
            tiles = "".join(
                f'<div class="tile{" look" if look else ""}"><b>{html.escape(big)}</b>'
                f"<span>{html.escape(small)}</span></div>"
                for big, small, look in rest[0]
            )
            out.append(f'<div class="tiles">{tiles}</div>')
        elif kind == "figure":
            images, title, shows, why = rest
            drawn = "".join(
                f'<img alt="{html.escape(title, quote=True)}" '
                f'src="data:image/png;base64,{base64.b64encode(data).decode("ascii")}">'
                for _, data in images
            )
            out.append(
                f"<figure>{drawn}<figcaption><b>{_text(title)}</b> {_text(shows)} "
                f"<b>Why it matters.</b> {_text(why)}</figcaption></figure>"
            )
        elif kind == "table":
            rows = "".join(
                f"<tr><th>{_text(head)}</th><td>{_text(text)}{mark(keys, numbers)}</td></tr>"
                for head, text, keys in rest[0]
            )
            out.append(f"<table>{rows}</table>")
        elif kind == "grid":
            title, head, rows, after = rest
            top = "".join(f"<th>{html.escape(cell)}</th>" for cell in head)
            body = "".join("<tr>" + "".join(_cell(c) for c in row) + "</tr>" for row in rows)
            out.append(f'<h3>{html.escape(title)}</h3><table class="grid"><tr>{top}</tr>{body}</table>')
            out.extend(f"<p>{_text(text)}</p>" for text in after)
        elif kind == "code":
            out.append(f"<pre><code>{html.escape(rest[0])}</code></pre>")
        elif kind == "note":
            out.append(_note(rest[0], numbers))
        elif kind == "links":
            items = "".join(
                f'<li><span class="label">{html.escape(label)}:</span> {_link(address)}</li>'
                for label, address in rest[0]
            )
            out.append(f"<ul>{items}</ul>")
        elif kind == "references":
            items = []
            for key in numbers:
                text, address = split_address(REFERENCES[key][1])
                items.append(f"<li>{html.escape(text)}{_link(address) if address else ''}</li>")
            out.append(f"<ol>{''.join(items)}</ol>")
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f"<title>{html.escape(blocks[0][1])}</title><style>{_STYLE}</style></head><body>\n"
        + "\n".join(out) + "\n</body></html>\n"
    )
