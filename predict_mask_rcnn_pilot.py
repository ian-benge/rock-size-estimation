"""Run the saved RGB Mask R-CNN checkpoint on native-size calibrated pilot frames."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from mask_rcnn import build_model, label_map, load_image, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    selection = checkpoint["selected"]
    model = build_model().to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    model.eval()
    model.roi_heads.score_thresh = selection["confidence"]
    args.output.mkdir(parents=True, exist_ok=True)
    for sample in manifest["samples"]:
        frame_id = sample["sample_id"]
        path = args.dataset / sample["files"]["rgb.png"]["path"]
        rgb = load_image(path)
        height, width = rgb.shape[:2]
        model.transform.min_size = (min(height, width),)
        model.transform.max_size = max(height, width)
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)
        labels = label_map(
            predict(model, image, device), selection["confidence"], selection["mask_threshold"], 80
        )
        Image.fromarray(labels).save(args.output / f"frame_{frame_id}.png")
        print(f"Calibrated pilot {frame_id}: {labels.max()} predicted masks.", flush=True)
    metadata = {
        "checkpoint": str(args.checkpoint),
        "epoch": selection["epoch"],
        "confidence": selection["confidence"],
        "mask_threshold": selection["mask_threshold"],
        "minimum_area_px": 80,
        "resolution": "native",
    }
    (args.output / "inference.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
