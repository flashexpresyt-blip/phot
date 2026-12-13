#!/usr/bin/env python3
"""Downloads Apple's Core ML Depth Anything V2 (small, F16) into Models/.

Walks the Hugging Face file tree so it works whatever the internal layout of the .mlpackage is.
Uses only the Python standard library.
"""
import json
import os
import sys
import urllib.parse
import urllib.request

REPO = "apple/coreml-depth-anything-v2-small"
PACKAGE = "DepthAnythingV2SmallF16.mlpackage"
DEST_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Models")


def list_tree(path):
    url = f"https://huggingface.co/api/models/{REPO}/tree/main/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def walk(path):
    for item in list_tree(path):
        if item.get("type") == "directory":
            yield from walk(item["path"])
        elif item.get("type") == "file":
            yield item["path"]


def main():
    files = list(walk(PACKAGE))
    if not files:
        print("No files found in the model package", file=sys.stderr)
        sys.exit(1)
    for rel in files:
        dest = os.path.join(DEST_ROOT, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        url = f"https://huggingface.co/{REPO}/resolve/main/{urllib.parse.quote(rel)}"
        print("Downloading", rel)
        urllib.request.urlretrieve(url, dest)
        print("  ", os.path.getsize(dest), "bytes")


if __name__ == "__main__":
    main()
