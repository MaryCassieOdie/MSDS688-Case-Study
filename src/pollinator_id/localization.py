"""Does Grad-CAM land on the specimen? Automatic localization scoring.

Three pieces:

1. **Specimen boxes** - iNaturalist has no bounding boxes, so an open-vocabulary
   detector (OWLv2, prompted with "a photo of a bee" etc.) finds the insect in
   each image. Boxes are cached to ``SPECIMEN_BOXES_CSV``. A hand-labelled
   sample (see ``export_annotation_sample`` / ``load_manual_boxes``) checks that
   the detector itself is trustworthy.
2. **Heatmap metrics** against each box:
   - *pointing game*: is the heatmap's peak inside the box?
   - *energy in box*: share of total heatmap mass inside the box
   - *lift*: energy in box / box share of the image (1.0 = chance)
   - *IoU*: overlap of the hottest ``top_frac`` of pixels with the box
3. **Occlusion test** - does the model actually *depend* on the specimen? Hide
   the box (fill with the image's mean colour) and, separately, an equal-size
   background patch; compare the drop in true-class confidence.

All boxes are stored normalised to [0, 1] (x0, y0, x1, y1) relative to the
original photo. The model input is a plain resize of the whole photo (no crop),
so normalised coordinates map directly onto it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

BOX_COLS = ["x0", "y0", "x1", "y1"]

# Text prompts per coarse group (config.SPECIES[].group); "an insect" is a fallback.
PROMPTS = {
    "bumble bee": ["a photo of a bumblebee", "a photo of a bee"],
    "other bee": ["a photo of a bee"],
    "butterfly": ["a photo of a butterfly"],
}
FALLBACK_PROMPT = "a photo of an insect"


# --------------------------------------------------------------------------- detection
class SpecimenDetector:
    """OWLv2 open-vocabulary detector (PyTorch, via Hugging Face ``transformers``).

    Colab has both libraries preinstalled; locally:
    ``pip install torch transformers`` (CPU is fine for a lite-mode sample).
    """

    def __init__(self, model_id: str = config.DETECTOR_MODEL, device: str | None = None):
        try:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError("Specimen detection needs PyTorch and transformers: "
                              "pip install torch transformers") from exc
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()

    def detect(self, image, prompts: list[str]) -> dict:
        """Best-scoring box for any prompt, normalised to the original image."""
        w, h = image.size
        inputs = self.processor(text=[prompts], images=image, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        # OWLv2 pads the image to a square before resizing, so boxes come back in
        # the padded square's frame: post-process at (side, side), then clip.
        side = max(w, h)
        # Newer transformers renamed post_process_object_detection; support both.
        post = (getattr(self.processor, "post_process_grounded_object_detection", None)
                or self.processor.post_process_object_detection)
        res = post(outputs=outputs, threshold=0.0, target_sizes=self.torch.tensor([[side, side]]))[0]
        if len(res["scores"]) == 0:
            return {"score": 0.0, "prompt": None, **dict.fromkeys(BOX_COLS, np.nan)}
        i = int(res["scores"].argmax())
        x0, y0, x1, y1 = res["boxes"][i].tolist()
        return {
            "score": float(res["scores"][i]),
            "prompt": prompts[int(res["labels"][i])],
            "x0": max(0.0, x0) / w, "y0": max(0.0, y0) / h,
            "x1": min(float(w), x1) / w, "y1": min(float(h), y1) / h,
        }


def prompts_for(label: str) -> list[str]:
    group = {s.scientific_name: s.group for s in config.SPECIES}.get(label)
    return PROMPTS.get(group, []) + [FALLBACK_PROMPT]


def detect_boxes(df: pd.DataFrame, image_dir: Path = config.IMAGE_DIR,
                 cache_csv: Path = config.SPECIMEN_BOXES_CSV,
                 min_score: float = config.DETECTOR_MIN_SCORE,
                 detector: SpecimenDetector | None = None) -> pd.DataFrame:
    """Detect the specimen in every row of ``df`` (needs ``filepath``, ``label``).

    Results are cached in ``cache_csv`` keyed by filepath, so re-runs only
    process new images. Returns one row per image with ``detected`` = score >=
    ``min_score``; undetected images are excluded from localization metrics.
    """
    from PIL import Image

    cache = pd.read_csv(cache_csv) if Path(cache_csv).exists() else pd.DataFrame(columns=["filepath"])
    todo = df[~df["filepath"].isin(cache["filepath"])]
    if len(todo):
        detector = detector or SpecimenDetector()
        rows = []
        for n, r in enumerate(todo.itertuples(), 1):
            img = Image.open(Path(image_dir) / r.filepath).convert("RGB")
            rows.append({"filepath": r.filepath, **detector.detect(img, prompts_for(r.label))})
            if n % 50 == 0:
                print(f"  detected {n}/{len(todo)}")
        cache = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True)
        Path(cache_csv).parent.mkdir(parents=True, exist_ok=True)
        cache.to_csv(cache_csv, index=False)
    out = df[["filepath"]].merge(cache, on="filepath", how="left")
    out["detected"] = out["score"].fillna(0) >= min_score
    out["box_area"] = (out["x1"] - out["x0"]) * (out["y1"] - out["y0"])
    return out


# ------------------------------------------------------------------ detector validation
def export_annotation_sample(df: pd.DataFrame, n: int = 100, out_dir: Path | None = None,
                             image_dir: Path = config.IMAGE_DIR, seed: int = config.SEED) -> Path:
    """Copy a random sample of images into one folder for hand-labelling.

    Upload the folder to https://www.makesense.ai (free, runs in the browser),
    draw one box per specimen with label ``specimen``, then *Actions -> Export
    Annotations -> "Single CSV file"*. Save the CSV as
    ``<DATA_DIR>/manual_boxes.csv`` and run ``load_manual_boxes``.
    """
    import shutil

    out_dir = Path(out_dir or config.DATA_DIR / "annotation_sample")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = df.sample(min(n, len(df)), random_state=seed)
    for fp in sample["filepath"]:
        shutil.copy(Path(image_dir) / fp, out_dir / Path(fp).name)
    sample[["filepath"]].assign(image_name=[Path(f).name for f in sample["filepath"]]) \
        .to_csv(out_dir / "_index.csv", index=False)
    return out_dir


def load_manual_boxes(path: Path = config.MANUAL_BOXES_CSV, index_csv: Path | None = None) -> pd.DataFrame:
    """Read hand-drawn boxes and return ``filepath`` + normalised x0..y1.

    Accepts either the makesense.ai single-CSV export (no header: label, x, y,
    width, height, image_name, image_width, image_height) or a simple CSV with
    columns ``filepath,x0,y0,x1,y1`` already normalised.
    """
    raw = pd.read_csv(path, header=None)
    if str(raw.iloc[0, 0]).strip() == "filepath":  # simple format with header
        return pd.read_csv(path)
    raw.columns = ["label", "x", "y", "w", "h", "image_name", "image_width", "image_height"]
    boxes = pd.DataFrame({
        "image_name": raw["image_name"],
        "x0": raw["x"] / raw["image_width"], "y0": raw["y"] / raw["image_height"],
        "x1": (raw["x"] + raw["w"]) / raw["image_width"], "y1": (raw["y"] + raw["h"]) / raw["image_height"],
    })
    # If several boxes were drawn on one image, keep the largest (the main specimen).
    boxes["area"] = (boxes.x1 - boxes.x0) * (boxes.y1 - boxes.y0)
    boxes = boxes.sort_values("area", ascending=False).drop_duplicates("image_name")
    index = pd.read_csv(index_csv or config.DATA_DIR / "annotation_sample" / "_index.csv")
    return index.merge(boxes, on="image_name")[["filepath", *BOX_COLS]]


def box_iou(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    """Row-wise IoU of two aligned frames of normalised boxes."""
    ix = (np.minimum(a.x1.values, b.x1.values) - np.maximum(a.x0.values, b.x0.values)).clip(0)
    iy = (np.minimum(a.y1.values, b.y1.values) - np.maximum(a.y0.values, b.y0.values)).clip(0)
    inter = ix * iy
    area = lambda d: (d.x1.values - d.x0.values) * (d.y1.values - d.y0.values)
    return inter / (area(a) + area(b) - inter + 1e-9)


def validate_detector(detected: pd.DataFrame, manual: pd.DataFrame, iou_threshold: float = 0.5) -> dict:
    m = manual.merge(detected[["filepath", "detected", *BOX_COLS]], on="filepath", suffixes=("_true", ""))
    truth = m[[f"{c}_true" for c in BOX_COLS]].set_axis(BOX_COLS, axis=1)
    iou = np.where(m["detected"], box_iou(truth, m[BOX_COLS]), 0.0)
    return {"n_labelled": len(m), "detection_rate": float(m["detected"].mean()),
            "mean_iou": float(iou.mean()), f"share_iou_ge_{iou_threshold}": float((iou >= iou_threshold).mean())}


# ------------------------------------------------------------------ heatmap metrics
def box_mask(box, shape) -> np.ndarray:
    h, w = shape
    x0, y0, x1, y1 = box
    mask = np.zeros((h, w), dtype=bool)
    mask[int(np.floor(y0 * h)):int(np.ceil(y1 * h)), int(np.floor(x0 * w)):int(np.ceil(x1 * w))] = True
    return mask


def upsample(heatmap: np.ndarray, size=config.IMG_SIZE) -> np.ndarray:
    import tensorflow as tf

    return tf.image.resize(heatmap[..., None].astype("float32"), size, method="bilinear").numpy()[..., 0]


def heatmap_metrics(heatmap: np.ndarray, box, size=config.IMG_SIZE, top_frac: float = 0.2) -> dict:
    """Localization scores of one Grad-CAM heatmap against one normalised box."""
    hm = np.clip(upsample(heatmap, size), 0, None)
    mask = box_mask(box, hm.shape)
    area = float(mask.mean())
    total = hm.sum()
    if total <= 0 or area == 0:  # flat heatmap or empty box: undefined
        return {"pointing_hit": np.nan, "energy_in_box": np.nan, "box_area": area,
                "lift": np.nan, "iou_top": np.nan}
    energy = float(hm[mask].sum() / total)
    peak = np.unravel_index(np.argmax(hm), hm.shape)
    hot = hm >= np.quantile(hm, 1 - top_frac)
    return {
        "pointing_hit": float(mask[peak]),
        "energy_in_box": energy,
        "box_area": area,
        "lift": energy / area,
        "iou_top": float((hot & mask).sum() / (hot | mask).sum()),
    }


# ------------------------------------------------------------------ occlusion test
def _background_box(box, max_area: float = 0.5):
    """Equal-size box that does not overlap ``box`` (corners tried in turn), or None."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw * bh > max_area:
        return None
    for cx, cy in [(0, 0), (1 - bw, 0), (0, 1 - bh), (1 - bw, 1 - bh)]:
        cand = (cx, cy, cx + bw, cy + bh)
        if cand[2] <= x0 or cand[0] >= x1 or cand[3] <= y0 or cand[1] >= y1:
            return cand
    return None


def occlusion_test(model, preprocess, raw_image: np.ndarray, box, true_index: int) -> dict:
    """True-class confidence on the original, specimen-hidden and background-hidden image."""
    h, w = raw_image.shape[:2]
    fill = raw_image.reshape(-1, 3).mean(0)
    hidden_spec = raw_image.copy()
    hidden_spec[box_mask(box, (h, w))] = fill
    bg = _background_box(box)
    batch = [raw_image, hidden_spec]
    if bg is not None:
        hidden_bg = raw_image.copy()
        hidden_bg[box_mask(bg, (h, w))] = fill
        batch.append(hidden_bg)
    probs = model.predict(preprocess(np.array(batch, dtype="float32", copy=True)), verbose=0)
    out = {
        "correct_original": bool(probs[0].argmax() == true_index),
        "conf_original": float(probs[0, true_index]),
        "conf_specimen_hidden": float(probs[1, true_index]),
        "still_correct_specimen_hidden": bool(probs[1].argmax() == true_index),
        "conf_background_hidden": float(probs[2, true_index]) if bg is not None else np.nan,
    }
    out["drop_specimen"] = out["conf_original"] - out["conf_specimen_hidden"]
    out["drop_background"] = out["conf_original"] - out["conf_background_hidden"]
    return out


# ------------------------------------------------------------------ plotting
def draw_box(ax, box, size, color="lime", lw=2):
    import matplotlib.patches as patches

    w, h = size[1], size[0]
    x0, y0, x1, y1 = box
    ax.add_patch(patches.Rectangle((x0 * w, y0 * h), (x1 - x0) * w, (y1 - y0) * h,
                                   fill=False, edgecolor=color, linewidth=lw))
