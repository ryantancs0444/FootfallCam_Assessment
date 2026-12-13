"""Extract the three exemplar images from the task PDF, plus tag crops.

Outputs under data/exemplars/ (gitignored):
  pdf_img_<i>.png          lossless copy of each embedded PDF image, in PDF order
  boxes.json               tag boxes (xyxy, pixels), taken from the project plan (checked visually in the brief)
  pdf_img_<i>_boxed.png    the image with its tag box drawn (for a visual check)
  tag_crop_<i>.png         tight crop of each tag box
  tag_crop_<i>_x6.png      6x enlarged crop (nearest neighbour, so real pixels show)

The boxes come from the task spec, so they are not hand labels of the dataset.

Usage (from the project folder):
  python scripts/extract_exemplars.py --pdf "D:\\3. Learning AI\\Specifications\\AI Evaluation Test.pdf"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import pymupdf  # PyMuPDF

REPO = Path(__file__).resolve().parents[1]
ENLARGE = 6

# Tag boxes checked visually in the spec. Index = position of the image in PDF order.
# image_size_wh is the expected size of the extracted image, used as a sanity check.
TAG_BOXES = [
    {"xyxy": [111, 73, 151, 100], "image_size_wh": [218, 233],
     "description": "green polo, front view"},
    {"xyxy": [88, 96, 109, 111], "image_size_wh": [157, 205],
     "description": "black hoodie, overhead"},
    {"xyxy": [52, 110, 73, 122], "image_size_wh": [130, 183],
     "description": "white shirt, overhead, upside down (rotated 180)"},
]


def extract_images(pdf_path: Path, out_dir: Path) -> list[Path]:
    """Save every distinct embedded image in the PDF as a PNG, in page order."""
    doc = pymupdf.open(pdf_path)
    saved: list[Path] = []
    seen_xrefs: set[int] = set()
    for page_no, page in enumerate(doc, start=1):
        for img in page.get_images(full=True):
            xref = img[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            pix = pymupdf.Pixmap(doc, xref)
            if pix.n - pix.alpha >= 4:  # CMYK to RGB
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            if pix.alpha:  # drop alpha, keep colour only
                pix = pymupdf.Pixmap(pix, 0)
            out = out_dir / f"pdf_img_{len(saved)}.png"
            pix.save(out)
            print(f"page {page_no}, xref {xref}: {pix.width}x{pix.height} -> {out.name}")
            saved.append(out)
    doc.close()
    return saved


def check_and_crop(i: int, img_path: Path, spec: dict, out_dir: Path) -> dict:
    """Verify size and box bounds, then save the boxed image, crop and 6x preview."""
    img = cv2.imread(str(img_path))  # BGR, shape (height, width, 3)
    if img is None:
        raise SystemExit(f"cannot read {img_path}")
    h, w = img.shape[:2]
    exp_w, exp_h = spec["image_size_wh"]
    if (w, h) != (exp_w, exp_h):
        print(f"WARNING {img_path.name}: size {w}x{h}, expected {exp_w}x{exp_h}")

    x1, y1, x2, y2 = spec["xyxy"]
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise SystemExit(f"box {spec['xyxy']} lies outside {img_path.name} ({w}x{h})")

    boxed = img.copy()
    cv2.rectangle(boxed, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 255), 1)
    cv2.imwrite(str(out_dir / f"pdf_img_{i}_boxed.png"), boxed)

    crop = img[y1:y2, x1:x2]  # rows = y, columns = x
    cv2.imwrite(str(out_dir / f"tag_crop_{i}.png"), crop)
    big = cv2.resize(crop, None, fx=ENLARGE, fy=ENLARGE, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out_dir / f"tag_crop_{i}_x{ENLARGE}.png"), big)
    print(f"tag_crop_{i}: box {spec['xyxy']} -> crop {crop.shape[1]}x{crop.shape[0]} px")

    return {
        "file": img_path.name,
        "description": spec["description"],
        "image_size_wh": [w, h],
        "xyxy": spec["xyxy"],
        "box_size_wh": [x2 - x1, y2 - y1],
        "crop_file": f"tag_crop_{i}.png",
        "preview_file": f"tag_crop_{i}_x{ENLARGE}.png",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", required=True, type=Path, help="path to the task PDF")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "exemplars")
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    images = extract_images(args.pdf, out_dir)
    if len(images) != len(TAG_BOXES):
        raise SystemExit(f"expected {len(TAG_BOXES)} embedded images, found {len(images)}")

    entries = [check_and_crop(i, p, spec, out_dir)
               for i, (p, spec) in enumerate(zip(images, TAG_BOXES))]

    boxes = {
        "source": "project plan (checked visually in the spec)",
        "coords": "xyxy, pixels, origin top-left, x2 and y2 exclusive",
        "tags": entries,
    }
    (out_dir / "boxes.json").write_text(json.dumps(boxes, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / 'boxes.json'}")


if __name__ == "__main__":
    main()
