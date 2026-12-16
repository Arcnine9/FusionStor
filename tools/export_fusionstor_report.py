#!/usr/bin/env python3
"""Export the FusionStor Markdown report as a self-contained HTML file.

Uses only the Python standard library. Images are embedded as Base64 and checked
against the source PNG/JPEG bytes.
"""

import base64
import hashlib
import html
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/exploration/FusionStor_Research_Report.md"
OUTPUT = ROOT / "docs/exploration/export/FusionStor_Research_Report.html"
VALIDATION = ROOT / "docs/exploration/export/validation.json"


def inline(text):
    escaped = html.escape(text, quote=False)
    code_values = []

    def save_code(match):
        code_values.append(f"<code>{match.group(1)}</code>")
        return f"\x00CODE{len(code_values)-1}\x00"

    escaped = re.sub(r"`([^`]+)`", save_code, escaped)
    escaped = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", escaped)
    for index, value in enumerate(code_values):
        escaped = escaped.replace(f"\x00CODE{index}\x00", value)
    return escaped


def is_table_separator(line):
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells)


def is_special(lines, index):
    line = lines[index].strip()
    if not line:
        return True
    if line.startswith(("#", "```", "---")):
        return True
    if re.match(r"^!\[[^]]*\]\([^)]+\)$", line):
        return True
    if re.match(r"^([-*]|\d+\.)\s+", line) or line.startswith(">"):
        return True
    return index + 1 < len(lines) and is_table_separator(lines[index + 1])


def image_html(line, base_dir, embedded):
    match = re.match(r"^!\[([^]]*)\]\(([^)]+)\)$", line.strip())
    if not match:
        return None
    alt, relative = match.groups()
    path = (base_dir / relative).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = path.read_bytes()
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    digest = hashlib.sha256(raw).hexdigest()
    payload = base64.b64encode(raw).decode("ascii")
    embedded.append({"path": str(path.relative_to(ROOT)), "sha256": digest, "bytes": len(raw)})
    return (f'<figure><img src="data:{mime};base64,{payload}" alt="{html.escape(alt)}" '
            f'loading="lazy"><figcaption>{html.escape(alt)}</figcaption></figure>')


def markdown_to_html(markdown, source):
    lines = markdown.splitlines()
    body = []
    toc = []
    embedded = []
    section_number = 0
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("```"):
            code = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code.append(lines[index])
                index += 1
            index += 1
            body.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading:
            level = len(heading.group(1))
            title = heading.group(2)
            section_number += 1
            anchor = f"section-{section_number}"
            toc.append((level, title, anchor))
            body.append(f'<h{level} id="{anchor}">{inline(title)}</h{level}>')
            index += 1
            continue
        if line == "---":
            body.append("<hr>")
            index += 1
            continue
        figure = image_html(line, SOURCE.parent, embedded)
        if figure:
            body.append(figure)
            index += 1
            continue
        if index + 1 < len(lines) and is_table_separator(lines[index + 1]):
            headers = [cell.strip() for cell in line.strip("|").split("|")]
            index += 2
            table_rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_rows.append([cell.strip() for cell in lines[index].strip().strip("|").split("|")])
                index += 1
            parts = ["<table><thead><tr>" + "".join(f"<th>{inline(cell)}</th>" for cell in headers) + "</tr></thead><tbody>"]
            for row in table_rows:
                parts.append("<tr>" + "".join(f"<td>{inline(cell)}</td>" for cell in row) + "</tr>")
            parts.append("</tbody></table>")
            body.append("".join(parts))
            continue
        if re.match(r"^[-*]\s+", line) or re.match(r"^\d+\.\s+", line):
            ordered = bool(re.match(r"^\d+\.", line))
            items = []
            pattern = r"^\d+\.\s+(.+)$" if ordered else r"^[-*]\s+(.+)$"
            while index < len(lines):
                match = re.match(pattern, lines[index].strip())
                if not match:
                    break
                items.append(f"<li>{inline(match.group(1))}</li>")
                index += 1
            tag = "ol" if ordered else "ul"
            body.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            continue
        if line.startswith(">"):
            quote = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote.append(lines[index].strip().lstrip("> "))
                index += 1
            body.append("<blockquote>" + "<br>".join(inline(item) for item in quote) + "</blockquote>")
            continue

        paragraph = [line]
        index += 1
        while index < len(lines) and not is_special(lines, index):
            paragraph.append(lines[index].strip())
            index += 1
        body.append("<p>" + " ".join(inline(item) for item in paragraph) + "</p>")

    toc_html = "".join(f'<a class="toc-level-{level}" href="#{anchor}">{html.escape(title)}</a>'
                       for level, title, anchor in toc if level <= 2)
    return "\n".join(body), toc_html, embedded


CSS = """
:root { color-scheme: light; }
body { margin: 0; color: #1f2933; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans CJK SC", sans-serif; line-height: 1.65; background: #f4f6f8; }
header { background: #172b4d; color: white; padding: 34px 24px; }
header h1 { max-width: 1180px; margin: auto; font-size: 28px; }
.layout { max-width: 1220px; margin: 0 auto; padding: 24px; display: grid; grid-template-columns: 230px minmax(0, 1fr); gap: 24px; }
nav { position: sticky; top: 20px; align-self: start; background: white; border-radius: 10px; padding: 16px; max-height: 90vh; overflow: auto; }
nav strong { display: block; margin-bottom: 10px; }
nav a { display: block; color: #385a7c; text-decoration: none; font-size: 12px; margin: 7px 0; }
nav .toc-level-2 { padding-left: 10px; }
main { background: white; border-radius: 10px; padding: 30px 38px; box-shadow: 0 2px 12px #0001; }
h1, h2, h3 { color: #172b4d; line-height: 1.3; }
h2 { border-top: 1px solid #dde3ea; padding-top: 26px; margin-top: 36px; }
table { border-collapse: collapse; width: 100%; margin: 18px 0; font-size: 13px; display: block; overflow-x: auto; }
th { background: #eaf0f6; color: #172b4d; }
th, td { padding: 8px 10px; border: 1px solid #d8dfe7; text-align: left; white-space: nowrap; }
tr:nth-child(even) { background: #f8fafc; }
figure { margin: 24px auto; text-align: center; }
figure img { display: block; max-width: 100%; height: auto; margin: auto; border: 1px solid #e3e7eb; }
figcaption { color: #5b6774; font-size: 12px; margin-top: 7px; }
code { background: #eef2f6; padding: 2px 5px; border-radius: 4px; font-family: "SFMono-Regular", Consolas, monospace; }
pre { background: #152238; color: #e5edf6; padding: 16px; border-radius: 8px; overflow-x: auto; }
pre code { background: transparent; padding: 0; }
blockquote { border-left: 4px solid #4c78a8; margin: 18px 0; padding: 10px 16px; background: #f0f5fa; color: #445464; }
a { color: #1d65a6; overflow-wrap: anywhere; }
@media (max-width: 900px) { .layout { grid-template-columns: 1fr; } nav { position: static; } main { padding: 20px; } }
@media print { body { background: white; } header { color: #172b4d; background: white; padding: 0; } .layout { display: block; padding: 0; } nav { display: none; } main { box-shadow: none; padding: 0; } figure { break-inside: avoid; } }
"""


def main():
    markdown = SOURCE.read_text(encoding="utf-8")
    body, toc, embedded = markdown_to_html(markdown, SOURCE)
    title_match = re.search(r"^#\s+(.+)$", markdown, re.MULTILINE)
    title = title_match.group(1) if title_match else "FusionStor Research Report"
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><header><h1>{html.escape(title)}</h1></header><div class="layout"><nav><strong>报告目录</strong>{toc}</nav><main>{body}</main></div></body></html>"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(document, encoding="utf-8")

    # Verify every embedded payload, not just the number of images.
    for item in embedded:
        marker = "base64,"
        payloads = re.findall(r"data:image/(?:png|jpeg);base64,([A-Za-z0-9+/=]+)", document)
        matched = [payload for payload in payloads if hashlib.sha256(base64.b64decode(payload)).hexdigest() == item["sha256"]]
        if not matched:
            raise RuntimeError(f"Embedded image failed hash validation: {item['path']}")
    validation = {
        "source": str(SOURCE.relative_to(ROOT)),
        "html": str(OUTPUT.relative_to(ROOT)),
        "image_count": len(embedded),
        "all_images_embedded": True,
        "sha256_verified": True,
        "images": embedded,
        "feishu_import_tested": False,
    }
    VALIDATION.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[EXPORT] Wrote {OUTPUT} with {len(embedded)} embedded images")


if __name__ == "__main__":
    main()
