#!/usr/bin/env python3
"""Stitches each lookalike's photo, Grad-CAM heatmap, and poison-oak
counterfactual into one side-by-side panel -- a plain-visual answer to
"where can you tell the difference", no text/jargon needed.
Run after gradcam.py and diffusion_counterfactual.py have both written to media/.

    python scripts/build_demo.py
"""
import pathlib

from PIL import Image

SPECIES = ["box-elder", "california-blackberry", "california-wild-grape", "skunkbush"]


def panel(species: str, idx: int = 0) -> Image.Image:
    original = Image.open(f"media/diffusion/{species}_{idx}_original.png").convert("RGB")
    heatmap = Image.open(f"media/gradcam/{species}_{idx}.png").convert("RGB")
    counterfactual = Image.open(f"media/diffusion/{species}_{idx}_to-poison-oak.png").convert("RGB")
    height = min(im.height for im in (original, heatmap, counterfactual))
    imgs = [im.resize((round(im.width * height / im.height), height)) for im in (original, heatmap, counterfactual)]
    strip = Image.new("RGB", (sum(im.width for im in imgs), height))
    x = 0
    for im in imgs:
        strip.paste(im, (x, 0))
        x += im.width
    return strip


def main():
    out_dir = pathlib.Path("media/demo")
    out_dir.mkdir(parents=True, exist_ok=True)
    for species in SPECIES:
        dest = out_dir / f"{species}.png"
        panel(species).save(dest)
        print(f"wrote {dest}")


if __name__ == "__main__":
    main()
