"""Fine-tune COCO Mask R-CNN on RGB rock masks and export instance label maps."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
import torch
import torchvision
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import masks_to_boxes


SCORE_THRESHOLDS = (0.15, 0.30, 0.45, 0.60, 0.75)
MASK_THRESHOLDS = (0.35, 0.50, 0.65)
CONNECTIVITY = np.ones((3, 3), dtype=bool)


def load_image(path):
    with Image.open(path) as image:
        return np.array(image)


def build_model():
    weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    model = maskrcnn_resnet50_fpn(
        weights=weights,
        trainable_backbone_layers=0,
        min_size=400,
        max_size=640,
        rpn_pre_nms_top_n_train=1000,
        rpn_pre_nms_top_n_test=800,
        rpn_post_nms_top_n_train=400,
        rpn_post_nms_top_n_test=300,
        box_batch_size_per_image=128,
        box_score_thresh=0.05,
        box_detections_per_img=100,
    )
    # Retain the pretrained RPN, with smaller proposals for distant rocks.
    model.rpn.anchor_generator = AnchorGenerator(
        sizes=((12,), (24,), (48,), (96,), (192,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )
    box_head = model.roi_heads.box_predictor
    model.roi_heads.box_predictor = FastRCNNPredictor(box_head.cls_score.in_features, 2)

    mask_head = model.roi_heads.mask_predictor
    transferred = MaskRCNNPredictor(mask_head.conv5_mask.in_channels, 256, 2)
    transferred.conv5_mask.load_state_dict(mask_head.conv5_mask.state_dict())
    # Initialize the single foreground class from the existing mask head.
    foreground_classes = [
        index for index, name in enumerate(weights.meta["categories"])
        if index > 0 and name != "N/A"
    ]
    with torch.no_grad():
        transferred.mask_fcn_logits.weight[0].copy_(mask_head.mask_fcn_logits.weight[0])
        transferred.mask_fcn_logits.bias[0].copy_(mask_head.mask_fcn_logits.bias[0])
        transferred.mask_fcn_logits.weight[1].copy_(
            mask_head.mask_fcn_logits.weight[foreground_classes].mean(dim=0)
        )
        transferred.mask_fcn_logits.bias[1].copy_(
            mask_head.mask_fcn_logits.bias[foreground_classes].mean()
        )
    model.roi_heads.mask_predictor = transferred
    return model


def training_example(image, masks, rng):
    if rng.random() < 0.5:
        image = image.flip(-1)
        masks = masks.flip(-1)
    image = (image * rng.uniform(0.85, 1.15)).clamp(0, 1)
    if rng.random() < 0.65:
        # Change illumination across the crop without changing its geometry.
        angle = rng.uniform(0.0, 2.0 * math.pi)
        height, width = image.shape[-2:]
        x = torch.linspace(-1, 1, width)
        y = torch.linspace(-1, 1, height)[:, None]
        distance = x * math.cos(angle) + y * math.sin(angle) - rng.uniform(-0.6, 0.6)
        transition = (0.5 + distance / rng.uniform(0.03, 0.16)).clamp(0, 1)
        image = image * (1 - rng.uniform(0.16, 0.42) * transition)
    boxes = masks_to_boxes(masks)
    boxes[:, 2:] += 1
    return image, {
        "boxes": boxes,
        "masks": masks,
        "labels": torch.ones(len(masks), dtype=torch.int64),
    }


@torch.inference_mode()
def predict(model, image, device):
    outputs = model([image.to(device)])[0]
    return (
        outputs["scores"].cpu().numpy(),
        outputs["boxes"].cpu().numpy(),
        outputs["masks"][:, 0].cpu().numpy(),
    )


def label_map(predictions, confidence, cutoff, minimum_area):
    scores, boxes, masks = predictions
    height, width = masks.shape[-2:]
    labels = np.zeros((height, width), dtype=np.uint16)
    next_id = 1
    # Reserve overlaps for the higher-confidence prediction.
    for index in np.argsort(-scores, kind="stable"):
        if scores[index] < confidence:
            break
        x0, y0, x1, y1 = boxes[index]
        rows = slice(max(0, math.floor(y0) - 2), min(height, math.ceil(y1) + 2))
        cols = slice(max(0, math.floor(x0) - 2), min(width, math.ceil(x1) + 2))
        region = labels[rows, cols]
        available = (masks[index, rows, cols] >= cutoff) & (region == 0)
        if np.count_nonzero(available) < minimum_area:
            continue
        pieces, count = ndimage.label(available, structure=CONNECTIVITY)
        areas = np.bincount(pieces.ravel(), minlength=count + 1)
        areas[0] = 0
        largest = areas.argmax()
        if areas[largest] >= minimum_area:
            region[pieces == largest] = next_id
            next_id += 1
    return labels


def match_metrics(labels, references, ignored, match_iou):
    """Score calibration with the same exclusive-mask assignment as MATLAB."""
    count_refs, count_predictions = int(references.max()), int(labels.max())
    rows = references[~ignored].astype(np.int64)
    cols = labels[~ignored].astype(np.int64)
    width = count_predictions + 1
    counts = np.bincount(
        rows * width + cols, minlength=(count_refs + 1) * width
    ).reshape(count_refs + 1, width)
    intersect = counts[1:, 1:]
    ref_areas = counts[1:, :].sum(axis=1, keepdims=True)
    pred_areas = counts[:, 1:].sum(axis=0, keepdims=True)
    prediction_count = np.count_nonzero(pred_areas)
    unions = ref_areas + pred_areas - intersect
    iou = intersect / np.maximum(unions, 1)
    eligible = (iou >= match_iou) & (intersect > 0)
    reward = np.where(eligible, min(count_refs, count_predictions) + 1 + iou, -1)
    ref, pred = linear_sum_assignment(reward, maximize=True)
    keep = eligible[ref, pred]
    ref, pred = ref[keep], pred[keep]
    overlap = intersect[ref, pred]
    coverage = overlap / ref_areas[ref, 0]
    precision = overlap / pred_areas[0, pred]
    near_complete = np.count_nonzero((coverage >= 0.85) & (precision >= 0.80))
    return np.array([
        count_refs, prediction_count, len(ref), near_complete, iou[ref, pred].sum()
    ])


def calibrate(model, images, references, device, minimum_area, match_iou):
    model.eval()
    predictions = {key: predict(model, images[key], device) for key in references}
    choices = []
    for confidence in SCORE_THRESHOLDS:
        for cutoff in MASK_THRESHOLDS:
            totals = np.zeros(5)
            for key in references:
                labels = label_map(predictions[key], confidence, cutoff, minimum_area)
                totals += match_metrics(labels, *references[key], match_iou)
            ref_count, prediction_count, matches, near_complete, iou_sum = totals
            choices.append({
                "f1": float(2 * matches / max(ref_count + prediction_count, 1)),
                "near_complete": int(near_complete),
                "mean_iou": float(iou_sum / max(matches, 1)),
                "matches": int(matches),
                "predictions": int(prediction_count),
                "confidence": confidence,
                "mask_threshold": cutoff,
            })
    return max(choices, key=rank)


def rank(scores):
    return scores["f1"], scores["near_complete"], scores["mean_iou"]


def save_checkpoint(path, parameters, selection):
    temporary = path.with_suffix(".tmp")
    state = {name: value.detach().cpu() for name, value in parameters.items()}
    torch.save({"state_dict": state, "selected": selection}, temporary)
    temporary.replace(path)


def write_predictions(model, images, device, minimum_area, output):
    checkpoint = torch.load(output / "rock_weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    best = checkpoint["selected"]
    model.eval()
    predictions_dir = output / "predictions"
    predictions_dir.mkdir(exist_ok=True)
    for key, image in images.items():
        labels = label_map(
            predict(model, image, device), best["confidence"], best["mask_threshold"], minimum_area
        )
        Image.fromarray(labels).save(predictions_dir / f"frame_{key}.png")
        print(f"Frame {key}: {labels.max()} predicted masks.", flush=True)
    print(f"Selected epoch {best['epoch']} with calibration F1 {best['f1']:.3f}.", flush=True)


def write_training_record(output, metadata, log):
    (output / "training.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=log[0].keys())
        writer.writeheader()
        writer.writerows(log)


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))
    minimum_area = dataset["minimumArea"]
    match_iou = dataset["matchIoU"]
    images, training, references = {}, {}, {}
    for frame in dataset["frames"]:
        key = frame["id"]
        prefix = args.data / f"frame_{key}"
        rgb = load_image(f"{prefix}_rgb.png")
        images[key] = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)
        if args.predict_only:
            continue
        if frame["split"] == "training":
            labels = load_image(f"{prefix}_labels.png")
            ids = np.unique(labels)
            training[key] = torch.from_numpy(
                (labels[None] == ids[ids > 0, None, None]).astype(np.uint8)
            )
        elif frame["split"] == "calibration":
            references[key] = (
                load_image(f"{prefix}_labels.png"), load_image(f"{prefix}_ignore.png").astype(bool)
            )
    model = build_model().to(device)
    if args.predict_only:
        write_predictions(model, images, device, minimum_area, args.output)
        return
    if not training or not references:
        raise ValueError("The dataset needs training and calibration crops.")

    trainable = {name: value for name, value in model.named_parameters() if value.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.learning_rate, weight_decay=1e-4)
    keys = list(training)
    print(
        f"Training on {len(keys)} crops and {sum(map(len, training.values()))} rocks, "
        f"calibrating on {len(references)} crops, device {device}.", flush=True
    )
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "weights": "MaskRCNN_ResNet50_FPN_Weights.COCO_V1",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "device": str(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "training_frames": keys,
        "calibration_frames": list(references),
        "evaluation_frames": [frame["id"] for frame in dataset["frames"] if frame["split"] == "evaluation"],
        "confidence_grid": SCORE_THRESHOLDS,
        "mask_threshold_grid": MASK_THRESHOLDS,
    }
    best = None
    log = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for key in rng.permutation(keys):
            image, target = training_example(images[key], training[key], rng)
            target = {name: tensor.to(device) for name, tensor in target.items()}
            optimizer.zero_grad(set_to_none=True)
            losses = model([image.to(device)], [target])
            loss = sum(losses.values())
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Training loss became non-finite on frame {key}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.values(), 10)
            optimizer.step()
            loss_sum += loss.item()
        mean_loss = loss_sum / len(keys)
        if epoch % 2 == 0 or epoch == 1 or epoch == args.epochs:
            choice = calibrate(model, images, references, device, minimum_area, match_iou)
            choice.update(epoch=epoch, loss=mean_loss)
            log.append(choice)
            if best is None or rank(choice) > rank(best):
                best = choice
                save_checkpoint(args.output / "rock_weights.pt", trainable, best)
            metadata.update(completed_epochs=epoch, selected=best)
            write_training_record(args.output, metadata, log)
            print(
                f"Epoch {epoch:2d}/{args.epochs} loss {mean_loss:.3f}  "
                f"calibration F1 {choice['f1']:.3f}  mean IoU {choice['mean_iou']:.3f}",
                flush=True,
            )
        else:
            print(f"Epoch {epoch:2d}/{args.epochs} loss {mean_loss:.3f}", flush=True)

    write_predictions(model, images, device, minimum_area, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=447)
    parser.add_argument("--predict-only", action="store_true", help="Use the saved checkpoint for inference.")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or args.learning_rate <= 0:
        parser.error("epochs, threads, and learning rate must be positive")
    run(args)


if __name__ == "__main__":
    main()
