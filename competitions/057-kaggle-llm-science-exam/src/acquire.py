"""固定版 OpenStax の目次と参照本文を取得する。"""

import argparse
import hashlib
import json
import subprocess
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BOOKS = {
    "biology-2e": ("osbooks-biology-bundle", "a73b8c673ef69733298df7f903eef15d945519e8"),
    "chemistry-2e": ("osbooks-chemistry-bundle", "78b742a7fed1379705c5d882cee1ebfab7f58dc9"),
    "college-physics-2e": (
        "osbooks-college-physics-bundle",
        "66fcef29596e3a32818162b837dd0c85b754cbad",
    ),
}


def acquire_book(root: Path, book: str, repo: str, revision: str) -> None:
    result = subprocess.run(
        ["gh", "api", f"repos/openstax/{repo}/git/trees/{revision}?recursive=1"],
        capture_output=True,
        check=True,
    )
    tree = json.loads(result.stdout)
    if tree["truncated"]:
        raise ValueError("Truncated corpus tree")
    files = {item["path"]: item for item in tree["tree"] if item["type"] == "blob"}
    manifest = {}

    def fetch(name: str) -> bytes:
        item = files[name]
        size = item["size"]
        if not 0 < size <= 2_000_000:
            raise ValueError(f"Unexpected corpus file size: {name}")
        path = root / book / name
        url = f"https://raw.githubusercontent.com/openstax/{repo}/{revision}/{name}"
        payload = b""
        if path.is_file():
            payload = path.read_bytes()
        else:
            for trial in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=30) as response:
                        payload = response.read(size + 1)
                    break
                except OSError:
                    if trial == 2:
                        raise
                    time.sleep(trial + 1)
        if (
            len(payload) != size
            or hashlib.sha1(f"blob {size}\0".encode() + payload).hexdigest() != item["sha"]
        ):
            raise ValueError(f"Corpus blob fingerprint differs: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        manifest[name] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "url": url,
            "size": size,
        }
        return payload

    collection = f"collections/{book}.collection.xml"
    toc = ET.fromstring(fetch(collection))
    docs = dict.fromkeys(
        node.attrib["document"] for node in toc.iter() if "document" in node.attrib
    )
    if not docs:
        raise ValueError(f"No CNXML modules in {book}")
    paths = [f"modules/{doc}/index.cnxml" for doc in docs]
    if sum(files[path]["size"] for path in paths) > 40_000_000:
        raise ValueError(f"Corpus budget exceeded: {book}")
    with ThreadPoolExecutor(max_workers=8) as executor:
        for _ in executor.map(fetch, paths):
            pass
    licenses = sorted(
        {node.attrib.get("url", "") for node in toc.iter() if node.tag.endswith("}license")}
    )
    (root / book / "manifest.json").write_text(
        json.dumps(
            {
                "book": book,
                "revision": revision,
                "license_urls": licenses,
                "collection": collection,
                "modules": paths,
                "files": manifest,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(book, len(paths), sum(item["size"] for item in manifest.values()), licenses, flush=True)


def acquire(root: Path) -> None:
    for book, (repo, revision) in BOOKS.items():
        acquire_book(root, book, repo, revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    acquire(parser.parse_args().output)
