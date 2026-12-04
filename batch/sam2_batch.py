#!/usr/bin/env python3
"""
SAM2 batch segmentation for large microscope slides (.czi) and normal images.

For each image in the input folder:
  1. Read a small overview of the whole slide.
  2. Find the tiles that contain root tissue. Skip empty background and
     black (unscanned) areas.
  3. Read those tiles at full detail and run SAM2 automatic mask generation.
  4. Save, for each tile: a label map, an overlay picture and a table of objects.
     Also save an overview picture showing which tiles were used, and one
     summary table for the whole run.

Example:
  python sam2_batch.py --input /data/input --output /data/output --max-tiles 25

Notes:
  - Tiles do not overlap, so an object that crosses a tile edge is cut in two.
  - For .czi files this reads the first channel / z-plane / time point, which is
    the color image for brightfield slides like the ones tested so far.
  - If a run stops partway, run the same command again: tiles that already
    have results are skipped.
"""
import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None

MODELS = {
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
    "large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
}
IMAGE_EXTS = {".czi", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}

STATS_FIELDS = [
    "image", "width", "height", "tissue_tiles", "processed_tiles",
    "sam2_seconds", "seconds_per_tile", "est_seconds_all_tissue_tiles",
]

SUMMARY_FIELDS = [
    "image", "tile_x", "tile_y", "object_id", "area_px",
    "bbox_x", "bbox_y", "bbox_w", "bbox_h", "predicted_iou", "stability_score",
]


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- image helpers

def to_raw(arr):
    """Squeeze to (h, w) or (h, w, 3) and flip CZI's BGR order to RGB."""
    arr = np.squeeze(arr)
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = arr[:, :, ::-1]
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, 2::-1]  # BGRA -> RGB
    return arr


def brightness_range(raw):
    """1st and 99th percentile of the scanned (non-black) pixels."""
    f = raw.astype(np.float32)
    gray = f.mean(axis=2) if f.ndim == 3 else f
    scanned = gray > 0
    vals = gray[scanned] if scanned.any() else gray.ravel()
    lo, hi = np.percentile(vals, (1, 99))
    if hi <= lo:
        hi = lo + 1
    return float(lo), float(hi)


def to_uint8_rgb(raw, lo, hi):
    """Stretch microscope values to 0-255 and make sure there are 3 channels."""
    f = raw.astype(np.float32)
    out = (np.clip((f - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    if out.ndim == 2:
        out = np.stack([out] * 3, axis=-1)
    return np.ascontiguousarray(out)


def tissue_mask(rgb, sat_thresh, dark_thresh):
    """True where a pixel looks like root tissue.

    Tissue is either colored (stained) or darker than the gray/white background.
    Pure black pixels are unscanned areas and never count.
    """
    f = rgb.astype(np.float32)
    mx = f.max(axis=2)
    mn = f.min(axis=2)
    gray = f.mean(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    scanned = gray > 8
    return scanned & ((sat > sat_thresh) | ((gray > 15) & (gray < dark_thresh)))


def overlay_image(rgb, masks, max_side=1024):
    """Colored overlay of all masks, shrunk for easy viewing."""
    out = rgb.astype(np.float32) / 255
    rng = np.random.default_rng(0)
    for m in masks:
        seg = m["segmentation"]
        out[seg] = out[seg] * 0.5 + rng.random(3) * 0.5
    img = Image.fromarray((out * 255).astype(np.uint8))
    img.thumbnail((max_side, max_side))
    return img


# ---------------------------------------------------------------- slide readers

class CziSlide:
    """Reads regions of a .czi file without loading the whole slide."""

    def __init__(self, path):
        from pylibCZIrw import czi as pyczi
        self._cm = pyczi.open_czi(str(path))
        self.doc = self._cm.__enter__()
        box = self.doc.total_bounding_rectangle
        self.x0, self.y0, self.width, self.height = box.x, box.y, box.w, box.h

    def read(self, x, y, w, h, zoom=1.0):
        return to_raw(self.doc.read(roi=(self.x0 + x, self.y0 + y, w, h), zoom=zoom))

    def close(self):
        self._cm.__exit__(None, None, None)


class PlainImage:
    """Normal image files (TIFF, PNG, JPG), loaded whole."""

    def __init__(self, path):
        arr = np.array(Image.open(path))
        self.arr = arr[:, :, :3] if arr.ndim == 3 else arr  # drop alpha if present
        self.height, self.width = self.arr.shape[:2]

    def read(self, x, y, w, h, zoom=1.0):
        crop = self.arr[y:y + h, x:x + w]
        if zoom < 1.0:
            img = Image.fromarray(crop)
            img = img.resize((max(1, round(crop.shape[1] * zoom)),
                              max(1, round(crop.shape[0] * zoom))))
            crop = np.array(img)
        return crop

    def close(self):
        pass


def open_slide(path):
    return CziSlide(path) if path.suffix.lower() == ".czi" else PlainImage(path)


# ---------------------------------------------------------------- main work

def choose_tiles(slide, args, out_dir, name):
    """Read an overview, find tiles with tissue, return the ones to process."""
    zoom = min(1.0, args.overview_size / max(slide.width, slide.height))
    raw = slide.read(0, 0, slide.width, slide.height, zoom=zoom)
    lo, hi = brightness_range(raw)
    overview = to_uint8_rgb(raw, lo, hi)
    tissue = tissue_mask(overview, args.sat_threshold, args.dark_threshold)
    sy = overview.shape[0] / slide.height
    sx = overview.shape[1] / slide.width

    t = args.tile_size
    candidates = []
    for ty in range(0, slide.height, t):
        for tx in range(0, slide.width, t):
            tw, th = min(t, slide.width - tx), min(t, slide.height - ty)
            y0, y1 = int(ty * sy), max(int(ty * sy) + 1, int((ty + th) * sy))
            x0, x1 = int(tx * sx), max(int(tx * sx) + 1, int((tx + tw) * sx))
            frac = float(tissue[y0:y1, x0:x1].mean())
            if frac >= args.min_tissue:
                candidates.append((tx, ty, tw, th, frac))

    total = (len(range(0, slide.height, t)) * len(range(0, slide.width, t)))
    chosen = list(candidates)
    if args.max_tiles and len(chosen) > args.max_tiles:
        chosen = random.Random(args.seed).sample(chosen, args.max_tiles)
        chosen.sort(key=lambda c: (c[1], c[0]))
    log(f"  slide {slide.width} x {slide.height}: {total} tiles, "
        f"{len(candidates)} with tissue, processing {len(chosen)}")
    args._tissue_tiles = len(candidates)

    # Overview picture: yellow = has tissue, green = processed
    img = Image.fromarray(overview)
    draw = ImageDraw.Draw(img)
    chosen_set = {(c[0], c[1]) for c in chosen}
    for tx, ty, tw, th, _ in candidates:
        color = (0, 200, 0) if (tx, ty) in chosen_set else (255, 200, 0)
        width = 3 if (tx, ty) in chosen_set else 1
        draw.rectangle([tx * sx, ty * sy, (tx + tw) * sx, (ty + th) * sy],
                       outline=color, width=width)
    img.thumbnail((2048, 2048))
    img.save(out_dir / f"{name}_overview_tiles.jpg", quality=90)
    return chosen, lo, hi


def process_image(path, mask_generator, args, summary_writer, stats_writer):
    name = path.stem
    out_dir = Path(args.output) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"\n=== {path.name}")
    slide = open_slide(path)
    try:
        tiles, lo, hi = choose_tiles(slide, args, out_dir, name)
        sam_seconds, done = 0.0, 0
        for i, (tx, ty, tw, th, frac) in enumerate(tiles, start=1):
            tile_name = f"{name}_x{tx}_y{ty}"
            csv_path = out_dir / f"{tile_name}_objects.csv"
            if csv_path.exists():
                log(f"  [{i}/{len(tiles)}] {tile_name}: already done, skipping")
                continue

            rgb = to_uint8_rgb(slide.read(tx, ty, tw, th, zoom=1.0), lo, hi)
            start = time.time()
            masks = mask_generator.generate(rgb)
            sam_seconds += time.time() - start
            done += 1
            masks = [m for m in masks if m["area"] >= args.min_area]
            masks.sort(key=lambda m: m["area"], reverse=True)
            log(f"  [{i}/{len(tiles)}] {tile_name}: {len(masks)} objects "
                f"in {time.time() - start:.1f}s (tissue {frac:.0%})")

            labels = np.zeros(rgb.shape[:2], dtype=np.uint16)
            for j, m in enumerate(masks, start=1):
                labels[m["segmentation"]] = j
            Image.fromarray(labels).save(out_dir / f"{tile_name}_labels.png")
            overlay_image(rgb, masks).save(out_dir / f"{tile_name}_overlay.jpg", quality=90)

            rows = []
            for j, m in enumerate(masks, start=1):
                bx, by, bw, bh = m["bbox"]
                rows.append({
                    "image": path.name, "tile_x": tx, "tile_y": ty, "object_id": j,
                    "area_px": int(m["area"]),
                    "bbox_x": round(tx + bx), "bbox_y": round(ty + by),
                    "bbox_w": round(bw), "bbox_h": round(bh),
                    "predicted_iou": round(float(m["predicted_iou"]), 3),
                    "stability_score": round(float(m["stability_score"]), 3),
                })
            # Write the per-tile table last: its presence marks the tile as done
            tmp = csv_path.with_suffix(".tmp")
            with open(tmp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
                w.writeheader()
                w.writerows(rows)
            os.replace(tmp, csv_path)
            summary_writer.writerows(rows)
        per_tile = sam_seconds / done if done else 0
        stats_writer.writerow({
            "image": path.name, "width": slide.width, "height": slide.height,
            "tissue_tiles": args._tissue_tiles, "processed_tiles": done,
            "sam2_seconds": round(sam_seconds, 1), "seconds_per_tile": round(per_tile, 2),
            "est_seconds_all_tissue_tiles": round(per_tile * args._tissue_tiles, 1),
        })
        log(f"  {done} tiles in {sam_seconds:.0f}s ({per_tile:.1f}s per tile). "
            f"All {args._tissue_tiles} tissue tiles would take about {per_tile * args._tissue_tiles / 60:.0f} min.")
    finally:
        slide.close()


def main():
    p = argparse.ArgumentParser(description="Run SAM2 on tissue tiles of large slide images.")
    p.add_argument("--input", required=True, help="folder with .czi or image files (searched recursively)")
    p.add_argument("--output", required=True, help="folder for results")
    p.add_argument("--model", default="base_plus", choices=MODELS)
    p.add_argument("--checkpoint-dir", default=os.environ.get("SAM2_CHECKPOINT_DIR", "/opt/sam2/checkpoints"))
    p.add_argument("--tile-size", type=int, default=2048, help="tile size in full-detail pixels")
    p.add_argument("--max-tiles", type=int, default=25, help="tissue tiles per image to process (0 = all)")
    p.add_argument("--max-images", type=int, default=0, help="stop after this many images (0 = all)")
    p.add_argument("--min-tissue", type=float, default=0.05, help="fraction of a tile that must be tissue")
    p.add_argument("--overview-size", type=int, default=4096, help="longest side of the overview used to find tissue")
    p.add_argument("--sat-threshold", type=float, default=0.12, help="color level that counts as stained tissue")
    p.add_argument("--dark-threshold", type=float, default=185, help="brightness below which a pixel counts as tissue")
    p.add_argument("--points-per-side", type=int, default=32)
    p.add_argument("--min-area", type=int, default=100, help="drop objects smaller than this many pixels")
    p.add_argument("--seed", type=int, default=0, help="seed for picking tiles, so runs are repeatable")
    args = p.parse_args()

    files = sorted(f for f in Path(args.input).rglob("*")
                   if f.is_file() and f.suffix.lower() in IMAGE_EXTS
                   and not f.name.startswith("._")            # Mac junk files
                   and "__MACOSX" not in f.parts)
    if args.max_images:
        files = files[:args.max_images]
    if not files:
        sys.exit(f"No images found in {args.input}")
    log(f"Found {len(files)} image(s)")

    import torch
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Using {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else
                             " -- no GPU found, this will be very slow"))
    config, ckpt = MODELS[args.model]
    model = build_sam2(config, str(Path(args.checkpoint_dir) / ckpt),
                       device=device, apply_postprocessing=False)
    mask_generator = SAM2AutomaticMaskGenerator(
        model,
        points_per_side=args.points_per_side,
        pred_iou_thresh=0.8,
        stability_score_thresh=0.9,
        min_mask_region_area=0,  # small objects are dropped with --min-area instead
    )

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary_objects.csv"
    new_file = not summary_path.exists()
    run_start = time.time()
    stats_path = out / "run_stats.csv"
    new_stats = not stats_path.exists()
    with open(summary_path, "a", newline="") as f, open(stats_path, "a", newline="") as sf, \
            torch.inference_mode():
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        stats_writer = csv.DictWriter(sf, fieldnames=STATS_FIELDS)
        if new_file:
            writer.writeheader()
        if new_stats:
            stats_writer.writeheader()
        for path in files:
            try:
                process_image(path, mask_generator, args, writer, stats_writer)
            except Exception as e:  # keep going if one file is broken
                log(f"  FAILED on {path.name}: {type(e).__name__}: {e}")
            f.flush()
            sf.flush()
    log(f"\nDone in {(time.time() - run_start) / 60:.1f} minutes. Results in {out}")


if __name__ == "__main__":
    main()
