"""Build docs/demo/index.html (a standalone page for GitHub Pages) from docs/demo/page.html.

page.html is the page body without document tags, which is also the form an
artifact viewer expects. This adds the doctype and the head metadata.

    python scripts/build_demo.py
"""

from pathlib import Path

HEAD = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>:root{padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style>
"""


def main() -> None:
    demo = Path(__file__).resolve().parents[1] / "docs" / "demo"
    page = (demo / "page.html").read_text(encoding="utf-8")
    (demo / "index.html").write_text(HEAD + page + "\n</html>\n", encoding="utf-8")
    print(f"wrote {demo / 'index.html'}")


if __name__ == "__main__":
    main()
