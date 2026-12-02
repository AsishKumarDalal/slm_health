#!/usr/bin/env python3
"""Read .docx files using only Python standard library.

A .docx file is a ZIP archive containing word/document.xml.
This script extracts the text (paragraphs + tables) from it.

Usage:
    python3 ref/scripts/read_docx.py <file.docx> [more.docx ...]
    python3 ref/scripts/read_docx.py --all      # read every .docx in ref/
"""

import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    lines = []
    for para in root.iter(f"{NS}p"):
        # Collect text from all runs, tabs, and breaks in the paragraph
        parts = []
        for node in para.iter():
            if node.tag == f"{NS}t" and node.text:
                parts.append(node.text)
            elif node.tag == f"{NS}tab":
                parts.append("\t")
            elif node.tag == f"{NS}br":
                parts.append("\n")
        text = "".join(parts).strip()
        if text:
            lines.append(text)
    return "\n".join(lines)


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 1

    if args[0] == "--all":
        files = sorted(Path(__file__).resolve().parent.parent.glob("*.docx"))
    else:
        files = [Path(a) for a in args]

    for f in files:
        print("=" * 70)
        print(f"FILE: {f.name}")
        print("=" * 70)
        try:
            print(docx_text(f))
        except Exception as e:
            print(f"[ERROR reading {f}: {e}]")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
