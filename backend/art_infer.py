#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
USAGE (Kaggle / local)
----------------------
# Single image:
python art_infer.py --input path/to/image.jpg

# A folder of images (recursively) and save a CSV of predictions:
python art_infer.py --input path/to/images_dir --csv-out predictions.csv

# If your weights are not in the same folder or not named "art_classifier.pth":
python art_infer.py --input img.jpg --weights /kaggle/input/your-dataset/art_classifier.pth

# If your checkpoint only has a state_dict and was trained with THIS project's DeepCNN:
python art_infer.py --input img.jpg --arch deepcnn

# Provide custom class names (either a .txt with one class per line, or a .json mapping {index: "label"}):
python art_infer.py --input img.jpg --labels classes.txt
# (Auto-discovers classes next to weights if --labels is omitted. Also attempts to read labels embedded in the checkpoint.)

# Show top-3 predictions instead of top-5:
python art_infer.py --input img.jpg --topk 3

# Debug what labels were found and from where:
python art_infer.py --input img.jpg --debug-labels

DEPENDENCIES
------------
- Python 3.9+
- torch, torchvision
- pillow (Pillow)
- pillow-heif (optional, to read .HEIC / .HEIF)
- numpy
- pandas (only if --csv-out is used)
- tqdm (optional, for nicer progress)

Notes
-----
- Expects an image size of 512x512 by default (will resize your inputs to 512x512).
- Looks for "art_classifier.pth" in the SAME directory as this file by default.
- Automatically uses GPU (CUDA) or Apple MPS if available; add --cpu to force CPU.
- Preprocessing matches training: images scaled to [0,1] without ImageNet mean/std normalization.
- Labels resolution priority:
  1) --labels file
  2) auto-discover file next to weights (classes.txt/json, labels.txt/json, <weights>.classes.txt/json ...)
  3) embedded in checkpoint (supports many common keys; see --debug-labels to inspect).
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision
    from torchvision import transforms
except Exception as e:
    print("Error importing torchvision. Please ensure torchvision is installed.", file=sys.stderr)
    raise

try:
    from PIL import Image, UnidentifiedImageError
except Exception as e:
    print("Error importing Pillow (PIL). Please ensure pillow is installed.", file=sys.stderr)
    raise

# Optional imports
try:
    import pandas as pd  # only needed if saving CSV
except Exception:
    pd = None

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x

# -------------------------
# Custom model (from training)
# -------------------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=True),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class DeepCNN(nn.Module):
    """
    Matches the architecture used during training:
    Input: 3x512x512 -> 5 conv blocks (SE + MaxPool) -> GAP -> MLP 512->512->num_classes
    """
    def __init__(self, num_styles: int):
        super().__init__()
        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                SEBlock(out_c),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            conv_block(3,   32),   # 512 -> 256
            conv_block(32,  64),   # 256 -> 128
            conv_block(64, 128),   # 128 -> 64
            conv_block(128,256),   # 64  -> 32
            conv_block(256,512),   # 32  -> 16
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_styles),
        )
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), 512)
        return self.classifier(x)

# -------------------------
# Utils
# -------------------------
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif"}

def is_image_file(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS

def find_images(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    files = []
    for ext in IMG_EXTS:
        files.extend(input_path.rglob(f"*{ext}"))
    return sorted(set(files))

def pil_open_any(path: Path) -> Image.Image:
    try:
        return Image.open(path)
    except UnidentifiedImageError:
        # For HEIC/HEIF, Pillow may need plugins. Try pillow-heif if available.
        try:
            import pillow_heif  # type: ignore
            pillow_heif.register_heif_opener()
            return Image.open(path)
        except Exception:
            raise

def load_labels_from_file(labels_path: Path) -> Optional[Dict[int, str]]:
    if not labels_path.exists():
        return None
    if labels_path.suffix.lower() == ".json":
        with open(labels_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Normalize keys to int; support {idx: "name"} or {"name": idx}
        out = {}
        for k, v in data.items():
            try:
                out[int(k)] = str(v)
            except Exception:
                try:
                    out[int(v)] = str(k)
                except Exception:
                    pass
        return out if out else None
    else:
        # Treat as txt; one label per line in index order
        with open(labels_path, "r", encoding="utf-8") as f:
            lines = [x.strip() for x in f.readlines() if x.strip()]
        return {i: name for i, name in enumerate(lines)}

def auto_discover_labels(weights_path: Path) -> Optional[Dict[int, str]]:
    # Try a few common names in the weights folder
    candidates = [
        weights_path.with_suffix(".labels.txt"),
        weights_path.with_suffix(".classes.txt"),
        weights_path.with_suffix(".labels.json"),
        weights_path.with_suffix(".classes.json"),
        weights_path.parent / "classes.txt",
        weights_path.parent / "labels.txt",
        weights_path.parent / "classes.json",
        weights_path.parent / "labels.json",
    ]
    for c in candidates:
        m = load_labels_from_file(c)
        if m:
            print(f"[INFO] Loaded labels from: {c}")
            return m
    return None

def _normalize_label_mapping(obj: Any) -> Optional[Dict[int, str]]:
    """Try to coerce various formats into {int: str} mapping."""
    # List/tuple of strings
    if isinstance(obj, (list, tuple)) and obj and all(isinstance(x, str) for x in obj):
        return {i: x for i, x in enumerate(obj)}
    # Dict-like
    if isinstance(obj, dict):
        # Case: {idx(int/str): name(str)}
        ok1 = all(isinstance(k, (int, str)) for k in obj.keys()) and all(isinstance(v, str) for v in obj.values())
        if ok1:
            out = {}
            for k, v in obj.items():
                try:
                    out[int(k)] = v
                except Exception:
                    return None
            return out
        # Case: {name(str): idx(int/str)} -> invert
        ok2 = all(isinstance(k, str) for k in obj.keys()) and all(isinstance(v, (int, str)) for v in obj.values())
        if ok2:
            out = {}
            for k, v in obj.items():
                try:
                    out[int(v)] = k
                except Exception:
                    return None
            return out
    return None

def extract_labels_from_ckpt(ckpt: Any, debug: bool=False) -> Optional[Dict[int, str]]:
    """Search many common places/keys for label names inside a checkpoint dict or module."""
    paths_checked = []
    def try_obj(name: str, obj: Any) -> Optional[Dict[int, str]]:
        m = _normalize_label_mapping(obj)
        if m is not None:
            if debug:
                print(f"[DEBUG] Using labels from key: {name} ({len(m)} classes)")
            return m
        return None

    # Module attribute
    if hasattr(ckpt, "classes"):
        m = try_obj("classes(attr)", getattr(ckpt, "classes"))
        if m: return m

    if isinstance(ckpt, dict):
        # Top-level obvious keys
        candidates = ["classes","idx_to_class","index_to_class","idx2label","class_names",
                      "styles","id2label","labels","names","label_names",
                      "class_to_idx","label2id"]  # last two will be inverted if needed
        for k in candidates:
            if k in ckpt:
                m = try_obj(k, ckpt[k])
                if m: return m
        # Nested common containers
        for cont in ["meta","config","args","hparams","info"]:
            if cont in ckpt and isinstance(ckpt[cont], dict):
                for k, v in ckpt[cont].items():
                    if any(s in k.lower() for s in ["class","label","style","name"]) and (isinstance(v, (list, tuple, dict))):
                        m = try_obj(f"{cont}.{k}", v)
                        if m: return m
    return None

def extract_labels_from_file(weights_path: Path, debug: bool=False) -> Optional[Dict[int, str]]:
    try:
        ckpt = torch.load(str(weights_path), map_location="cpu")
    except Exception as e:
        if debug:
            print(f"[DEBUG] Could not load checkpoint to read labels: {e}")
        return None
    return extract_labels_from_ckpt(ckpt, debug=debug)

def guess_arch_from_state(state_keys: List[str]) -> str:
    """Heuristic to guess the backbone architecture from state_dict keys."""
    keys = set(state_keys)
    # Custom DeepCNN? Look for SEBlock MLP inside features.*.6.fc.*
    import re
    if any(re.match(r"^features\.\d+\.6\.fc\.\d+\.(weight|bias)$", k) for k in state_keys):
        return "deepcnn"
    # ResNet-ish
    if any(k.startswith("layer4.") for k in keys) or "fc.weight" in keys:
        return "resnet50"
    # DenseNet-ish
    if any(k.startswith("features.denseblock") for k in keys) or ("classifier.weight" in keys and any("norm5" in k for k in keys)):
        return "densenet121"
    # MobileNet/EfficientNet-ish
    if any(k.startswith("features.") for k in keys) and "classifier.1.weight" in keys:
        return "mobilenet_v2"
    if any(k.startswith("features.") for k in keys) and "classifier.1.bias" in keys and any("blocks." in k for k in keys):
        return "efficientnet_b0"
    # Fallback
    return "resnet50"

def build_model(arch: str, num_classes: Optional[int]) -> nn.Module:
    """Build a model and adjust the final layer for num_classes if provided."""
    arch = arch.lower()
    if arch == "deepcnn":
        if num_classes is None:
            num_classes = 2
        return DeepCNN(num_classes)
    if arch == "resnet50":
        m = torchvision.models.resnet50(weights=None)
        if num_classes is not None:
            m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if arch == "resnet18":
        m = torchvision.models.resnet18(weights=None)
        if num_classes is not None:
            m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if arch == "densenet121":
        m = torchvision.models.densenet121(weights=None)
        if num_classes is not None:
            m.classifier = nn.Linear(m.classifier.in_features, num_classes)
        return m
    if arch == "mobilenet_v2":
        m = torchvision.models.mobilenet_v2(weights=None)
        if num_classes is not None:
            m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    if arch == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights=None)
        if num_classes is not None:
            m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(f"Unknown arch '{arch}'. Try one of: deepcnn, resnet50, resnet18, densenet121, mobilenet_v2, efficientnet_b0")

def infer_num_classes_from_state(state: Dict[str, torch.Tensor]) -> Optional[int]:
    # Prefer last Linear in classifier
    for k in ["fc.weight", "classifier.4.weight", "classifier.1.weight", "classifier.weight"]:
        if k in state and state[k].ndim == 2:
            return state[k].shape[0]
    candidates = [k for k in state if k.endswith(".weight") and state[k].ndim == 2]
    if candidates:
        candidates.sort()
        return state[candidates[-1]].shape[0]
    return None

def load_weights(weights_path: Path, arch: str = "auto", force_num_classes: Optional[int] = None, device: torch.device = torch.device("cpu")) -> Tuple[nn.Module, Optional[Dict[int, str]]]:
    """
    Load a model from a .pth file. Handles common checkpoint formats:
    - TorchScript (torch.jit.load)
    - A raw nn.Module saved with torch.save(model)
    - A dict with "model_state_dict" (or "state_dict")
    - A raw state_dict
    Returns (model, idx_to_label) where idx_to_label may be None.
    """
    # 1) TorchScript first
    try:
        scripted = torch.jit.load(str(weights_path), map_location=device)
        if isinstance(scripted, (torch.jit.ScriptModule, torch.jit.RecursiveScriptModule)):
            model = scripted
            model.eval()
            return model, None
    except Exception:
        pass

    ckpt = None
    try:
        ckpt = torch.load(str(weights_path), map_location=device)
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint from {weights_path}: {e}")

    # 2) If it's a full Module
    if isinstance(ckpt, nn.Module):
        model = ckpt
        model.to(device).eval()
        # Do not attempt labels here; main() will re-open ckpt on CPU and extract with a richer heuristic.
        return model, None

    # 3) If it's a dict
    state = None
    if isinstance(ckpt, dict):
        for key in ["model_state_dict", "state_dict", "model"]:
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                break
        if state is None and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            state = ckpt

    if state is None:
        raise RuntimeError("Unsupported checkpoint format. Expected a ScriptModule, nn.Module, or a dict containing 'model_state_dict' / raw state_dict.")

    # Infer num_classes if not given
    num_classes = force_num_classes or (ckpt.get("num_classes") if isinstance(ckpt, dict) else None)
    if num_classes is None:
        num_classes = infer_num_classes_from_state(state)

    # Guess/choose architecture
    if arch == "auto":
        arch = guess_arch_from_state(list(state.keys()))

    model = build_model(arch, num_classes)

    # Try to load state_dict
    try:
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            msg = []
            if missing:
                msg.append(f"Missing keys: {len(missing)} (first 8): {missing[:8]}")
            if unexpected:
                msg.append(f"Unexpected keys: {len(unexpected)} (first 8): {unexpected[:8]}")
            if msg:
                warnings.warn("State dict loaded with non-strict match. " + " | ".join(msg))
    except RuntimeError as e:
        raise RuntimeError(f"Could not load weights with arch='{arch}'. "
                           f"If you trained with a custom model, try '--arch deepcnn'. "
                           f"Original error: {e}")

    model.to(device).eval()
    return model, None  # labels extracted later by main()

def make_transform(image_size: int = 512):
    # Match training: resize -> tensor in [0,1] (no ImageNet mean/std normalization)
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

@torch.no_grad()
def predict_batch(model: nn.Module, images: List[Image.Image], device: torch.device, image_size: int = 512) -> torch.Tensor:
    tfm = make_transform(image_size)
    tensors = []
    for img in images:
        if img.mode != "RGB":
            img = img.convert("RGB")
        tensors.append(tfm(img))
    batch = torch.stack(tensors, dim=0).to(device, non_blocking=True)
    logits = model(batch)
    if isinstance(logits, (list, tuple)):
        logits = logits[0]
    probs = F.softmax(logits, dim=1)
    return probs

def topk_from_probs(probs: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.topk(probs, k=min(k, probs.shape[1]), dim=1)

def readable_labels(indices: List[int], idx_to_label: Optional[Dict[int, str]]) -> List[str]:
    out = []
    for i in indices:
        if idx_to_label and int(i) in idx_to_label:
            out.append(idx_to_label[int(i)])
        else:
            out.append(str(int(i)))
    return out

def pick_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def main():
    parser = argparse.ArgumentParser(description="Simple 512x512 Art Classifier Inference Script (DeepCNN-ready)")
    parser.add_argument("--input", required=True, type=str, help="Path to an image file or a directory containing images.")
    parser.add_argument("--weights", type=str, default=None, help="Path to .pth weights. Defaults to ./art_classifier.pth next to this script.")
    parser.add_argument("--arch", type=str, default="auto", help="Backbone to build if loading a state_dict (auto|deepcnn|resnet50|resnet18|densenet121|mobilenet_v2|efficientnet_b0).")
    parser.add_argument("--labels", type=str, default=None, help="Optional: .txt (one class per line) or .json mapping {index: label}. If omitted, the script looks for a file next to the weights, then inside the checkpoint.")
    parser.add_argument("--topk", type=int, default=5, help="How many top predictions to show/save.")
    parser.add_argument("--image-size", type=int, default=512, help="Image size for preprocessing (default: 512).")
    parser.add_argument("--csv-out", type=str, default=None, help="If set and --input is a folder, save predictions to this CSV.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for folder inference.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA/MPS is available.")
    parser.add_argument("--debug-labels", action="store_true", help="Print where labels were found (file/ckpt key).")
    args = parser.parse_args()

    # Resolve paths
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] Input path does not exist: {input_path}", file=sys.stderr)
        sys.exit(1)

    # Determine weights path
    if args.weights is not None:
        weights_path = Path(args.weights)
    else:
        weights_path = Path(__file__).resolve().parent / "art_classifier.pth"
    if not weights_path.exists():
        print(f"[ERROR] Weights not found at: {weights_path}", file=sys.stderr)
        sys.exit(1)

    # Device
    device = pick_device(force_cpu=args.cpu)

    # Load model
    model, _ = load_weights(weights_path, arch=args.arch, device=device)

    # Resolve labels priority: explicit -> auto-discovered file -> from checkpoint
    explicit_labels = Path(args.labels) if args.labels else None
    idx_to_label = None
    src = None

    if explicit_labels:
        idx_to_label = load_labels_from_file(explicit_labels)
        src = f"file:{explicit_labels}"
    if idx_to_label is None:
        idx_to_label = auto_discover_labels(weights_path)
        if idx_to_label is not None:
            src = "auto-file"
    if idx_to_label is None:
        idx_to_label = extract_labels_from_file(weights_path, debug=args.debug_labels)
        if idx_to_label is not None and not src:
            src = "ckpt"

    if args.debug_labels:
        if idx_to_label is None:
            print("[DEBUG] No label names found (will print numeric class indices). Provide --labels or classes.txt next to weights.", file=sys.stderr)
        else:
            print(f"[DEBUG] Label names loaded from: {src} ({len(idx_to_label)} classes)")

    # Process single file or folder
    if input_path.is_file():
        try:
            img = pil_open_any(input_path)
        except Exception as e:
            if input_path.suffix.lower() in {".heic", ".heif"}:
                print(f"[ERROR] Failed to open image: {input_path} ({e}). Try: pip install pillow-heif, then retry.", file=sys.stderr)
            else:
                print(f"[ERROR] Failed to open image: {input_path} ({e})", file=sys.stderr)
            sys.exit(1)
        probs = predict_batch(model, [img], device=device, image_size=args.image_size)
        values, indices = topk_from_probs(probs, args.topk)
        values = values[0].tolist()
        indices = indices[0].tolist()
        names = readable_labels(indices, idx_to_label)
        print(f"\nFile: {input_path}")
        for rank, (name, idx, prob) in enumerate(zip(names, indices, values), start=1):
            print(f"  {rank}. {name} (class {idx}) -> {prob:.4f}")
    else:
        paths = find_images(input_path)
        if not paths:
            print(f"[ERROR] No images found under: {input_path}", file=sys.stderr)
            sys.exit(1)
        bs = max(1, int(args.batch_size))
        rows = []
        # Simple manual batching
        for i in tqdm(range(0, len(paths), bs), total=(len(paths)+bs-1)//bs, desc="Predicting"):
            batch_paths = paths[i:i+bs]
            batch_imgs = []
            kept_paths = []
            for p in batch_paths:
                try:
                    batch_imgs.append(pil_open_any(p))
                    kept_paths.append(p)
                except Exception as e:
                    print(f"[WARN] Skipping unreadable image: {p} ({e})", file=sys.stderr)
            if not batch_imgs:
                continue
            probs = predict_batch(model, batch_imgs, device=device, image_size=args.image_size)
            topv, topi = topk_from_probs(probs, args.topk)
            for p, vrow, irow in zip(kept_paths, topv, topi):
                indices = irow.tolist()
                values = vrow.tolist()
                names = readable_labels(indices, idx_to_label)
                row = {
                    "file": str(p),
                    "top1_index": int(indices[0]),
                    "top1_label": names[0],
                    "top1_prob": float(values[0]),
                    "topk_indices": json.dumps([int(x) for x in indices]),
                    "topk_labels": json.dumps(names),
                    "topk_probs": json.dumps([float(x) for x in values]),
                }
                rows.append(row)

        if args.csv_out:
            if pd is None:
                print("[ERROR] pandas is not installed, cannot save CSV. Install pandas or omit --csv-out.", file=sys.stderr)
                sys.exit(1)
            out_path = Path(args.csv_out)
            df = pd.DataFrame(rows)
            df.to_csv(out_path, index=False)
            print(f"\nSaved predictions to: {out_path.resolve()}")
        else:
            # Print a brief summary
            print("\nSample results (first 5):")
            for r in rows[:5]:
                print(f"- {Path(r['file']).name}: {r['top1_label']} ({r['top1_prob']:.4f})")
            print("\nTip: use --csv-out predictions.csv to save all results.")

if __name__ == "__main__":
    main()