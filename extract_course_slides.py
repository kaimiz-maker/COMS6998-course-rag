"""Convert course decks into page-addressable source JSONL."""

import argparse
from pathlib import Path
import posixpath
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from rag import read_jsonl, stable_json

LECTURES = range(1, 11)


def read_pages(path):
    """Yield (locator, text) for each page of a PDF ("p. N") or slide of a PPTX ("slide N")."""
    if path.suffix.lower() == ".pdf":
        import pymupdf

        with pymupdf.open(path) as document:
            for number, page in enumerate(document, 1):
                yield f"p. {number}", page.get_text(sort=True)
        return

    with ZipFile(path) as archive:
        presentation = ET.fromstring(archive.read("ppt/presentation.xml"))
        relationships = ET.fromstring(archive.read("ppt/_rels/presentation.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in relationships}
        relationship_id = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        drawing_text = "{http://schemas.openxmlformats.org/drawingml/2006/main}t"
        for number, slide in enumerate(presentation.findall("./{*}sldIdLst/{*}sldId"), 1):
            target = targets[slide.attrib[relationship_id]]
            member = (
                target.lstrip("/")
                if target.startswith("/")
                else posixpath.normpath("ppt/" + target)
            )
            xml = ET.fromstring(archive.read(member))
            yield f"slide {number}", " ".join(item.text or "" for item in xml.iter(drawing_text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prior-ocr", type=Path, help="Earlier source JSONL for image-only pages")
    args = parser.parse_args()
    fallback = {
        (item["source_key"], segment["locator"]): segment["text"]
        for item in (read_jsonl(args.prior_ocr) if args.prior_ocr else [])
        for segment in item["segments"]
    }
    paths = {}
    for path in args.directory.iterdir():
        match = re.match(r"lecture-(\d+)\b", path.stem, re.I)
        if match and path.suffix.lower() in {".pdf", ".pptx"}:
            number = int(match[1])
            if number in paths:
                parser.error(f"Multiple files for lecture {number}")
            paths[number] = path
    if set(paths) != set(LECTURES):
        parser.error(f"Supply exactly one deck for each lecture from 1 through {LECTURES[-1]}")

    records = []
    for number, path in sorted(paths.items()):
        pages = list(read_pages(path))
        segments = []
        reused = 0
        for locator, content in pages:
            text = " ".join(content.split())
            if not text and (path.name, locator) in fallback:
                text = fallback[path.name, locator].strip()
                reused += bool(text)
            if text:
                segments.append({"locator": locator, "text": text})
        if not segments:
            parser.error(f"No usable text extracted from {path.name}")
        print(f"Lecture {number}: {len(segments)}/{len(pages)} pages, {reused} reused OCR pages")
        records.append(
            {
                "source_key": path.name,
                "kind": "slides",
                "title": path.stem,
                "uri": "",
                "segments": segments,
            }
        )
    args.output.write_text(
        "".join(stable_json(record) + "\n" for record in records), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
