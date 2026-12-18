#!/usr/bin/env python3
"""mdBook preprocessor: add the MrDocs API reference to the book.

Reads the pages MrDocs wrote to reference/ (next to book.toml) and appends them
after the existing chapters as an "API reference" part: one chapter per page,
nested as the symbols are (namespace, then its members; an overload set, then
its overloads). Each page keeps its path, so MrDocs's relative links work.

The placement comes from the data-* attributes that the page wrapper in
mrdocs-addons/ puts on each page. Without reference/index.html the book is
returned unchanged.
"""

import json
import sys
from html.parser import HTMLParser
from pathlib import Path

REFERENCE_DIR = "reference"
PART_TITLE = "API reference"


class PageHeader(HTMLParser):
    """Collects the attributes of the first <div> in the text fed to it."""

    def __init__(self) -> None:
        super().__init__()
        self.attrs: dict[str, str] | None = None

    def handle_starttag(self, tag, attrs):
        if self.attrs is None and tag == "div":
            self.attrs = {k: v or "" for k, v in attrs}


def drop_blank_lines(text: str) -> str:
    """Remove blank lines outside <pre>.

    A blank line ends a raw HTML block in Markdown, and what follows it could
    be read as Markdown. Inside <pre> they are content, so they stay.
    """
    out, in_pre = [], False
    for line in text.split("\n"):
        if "<pre" in line:
            in_pre = True
        if line.strip() or in_pre:
            out.append(line)
        if "</pre>" in line:
            in_pre = False
    return "\n".join(out)


def read_page(path: Path, root: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    header = PageHeader()
    header.feed(text.split("\n", 1)[0])
    attrs = header.attrs or {}
    if attrs.get("class") != "mrdocs-page":
        sys.exit(f"mdbook-reference: {path} was not written with the page "
                 f"wrapper in mrdocs-addons/; regenerate {REFERENCE_DIR}/")
    return {
        "id": attrs["data-id"],
        "name": attrs["data-name"],
        "parent": attrs["data-parent"],
        "overloads": attrs.get("data-overloads", "").split(),
        "path": str(Path(REFERENCE_DIR) / path.relative_to(root)
                    .with_suffix(".md")),
        "content": drop_blank_lines(text),
    }


def reference_chapter(root: Path, number: int) -> dict:
    pages = {}
    for path in sorted(root.rglob("*.html")):
        page = read_page(path, root)
        pages[page["id"]] = page

    # Where each page goes: under its parent, except that an overload goes
    # under its overload set.
    owner = {id: page["parent"] for id, page in pages.items()}
    for page in pages.values():
        for member in page["overloads"]:
            owner[member] = page["id"]
    children: dict[str, list[str]] = {}
    for id, parent in owner.items():
        children.setdefault(parent, []).append(id)

    tops = children.get("", [])
    if len(tops) != 1:
        sys.exit(f"mdbook-reference: expected one global namespace page in "
                 f"{REFERENCE_DIR}/, found {len(tops)}")

    placed = 0

    def chapter(id: str, number: list[int], parents: list[str]) -> dict:
        nonlocal placed
        placed += 1
        page = pages[id]
        name = page["name"] or "Global namespace"
        kids = sorted(children.get(id, []),
                      key=lambda k: (pages[k]["name"], pages[k]["path"]))
        return {"Chapter": {
            "name": name,
            "content": page["content"],
            # mdBook nests only numbered chapters in the sidebar.
            "number": number,
            "sub_items": [chapter(k, number + [i], parents + [name])
                          for i, k in enumerate(kids, start=1)],
            "path": page["path"],
            "source_path": None,
            "parent_names": parents,
        }}

    top = chapter(tops[0], [number], [])
    if placed != len(pages):
        print(f"mdbook-reference: {len(pages) - placed} of {len(pages)} pages "
              f"in {REFERENCE_DIR}/ have no parent page and are left out",
              file=sys.stderr)
    return top


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "supports":
        return 0

    context, book = json.load(sys.stdin)
    root = Path(context["root"]) / REFERENCE_DIR
    if (root / "index.html").is_file():
        numbers = [item["Chapter"]["number"][0] for item in book["items"]
                   if "Chapter" in item and item["Chapter"]["number"]]
        number = max(numbers, default=0) + 1
        book["items"] += [{"PartTitle": PART_TITLE},
                          reference_chapter(root, number)]

    json.dump(book, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
