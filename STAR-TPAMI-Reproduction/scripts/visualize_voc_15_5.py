import os, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

os.chdir("/content/STAR-TPAMI")
import models.model as module_arch

VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
    "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor"
]

def get_voc_palette(n=256):
    palette = np.zeros((n, 3), dtype=np.uint8)
    for j in range(n):
        lab = j
        r = g = b = 0
        for i in range(8):
            r |= ((lab >> 0) & 1) << (7 - i)
            g |= ((lab >> 1) & 1) << (7 - i)
            b |= ((lab >> 2) & 1) << (7 - i)
            lab >>= 3
        palette[j] = [r, g, b]
    palette[255] = [224, 224, 192]
    return palette

PALETTE = get_voc_palette()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = json.load(open("configs/config_voc.json"))
arch_args = dict(cfg["arch"]["args"])

def load_model(classes, ckpt_path):
    model = getattr(module_arch, cfg["arch"]["type"])(classes=classes, **arch_args)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()

root_models = Path("/content/drive/MyDrive/ciss_lab/saved_voc/models")
model_s0    = load_model([15],    root_models / "overlap_15-5_STAR/step_0/checkpoint-epoch60.pth")
model_basic = load_model([15, 5], root_models / "overlap_15-5_STAR/step_1/checkpoint-epoch60.pth")
model_lite  = load_model([15, 5], root_models / "overlap_15-5_STAR-Lite/step_1/checkpoint-epoch60.pth")
print("三个模型加载完成！")

mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

@torch.no_grad()
def predict_mask(model, pil_img):
    arr = np.array(pil_img, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    x = (x - mean) / std
    out, _, _ = model(x, ret_intermediate=False)
    out = F.interpolate(out, size=(pil_img.height, pil_img.width), mode="bilinear", align_corners=False)
    probs = torch.sigmoid(out)
    max_p, pred = probs.max(dim=1)
    pred = pred + 1
    pred[max_p < 0.5] = 0
    return pred[0].cpu().numpy().astype(np.uint8)

voc_root = Path("/content/voc_local/VOCdevkit/VOC2012")
val_ids = (voc_root / "ImageSets/Segmentation/val.txt").read_text().split()

picked, seen_new = [], set()
for img_id in val_ids:
    gt = np.array(Image.open(voc_root / "SegmentationClass" / f"{img_id}.png"))
    uniq = set(np.unique(gt).tolist()) - {0, 255}
    old_in, new_in = uniq & set(range(1, 16)), uniq & set(range(16, 21))
    if old_in and (new_in - seen_new):
        picked.append((img_id, sorted(old_in), sorted(new_in)))
        seen_new |= (new_in - seen_new)
    if len(picked) == 4:
        break

fig, axes = plt.subplots(len(picked), 5, figsize=(20, 3.8 * len(picked)), squeeze=False)
titles = ["Input Image", "Ground Truth", "Step 0 (0-15)", "STAR-Basic (0-20)", "STAR-Lite (0-20)"]

all_shown = set()
for row, (img_id, o, n) in enumerate(picked):
    img = Image.open(voc_root / "JPEGImages" / f"{img_id}.jpg").convert("RGB")
    gt  = np.array(Image.open(voc_root / "SegmentationClass" / f"{img_id}.png"))
    p0  = predict_mask(model_s0, img)
    pb  = predict_mask(model_basic, img)
    pl  = predict_mask(model_lite, img)
    all_shown |= (set(np.unique(gt)) | set(np.unique(p0)) | set(np.unique(pb)) | set(np.unique(pl))) - {0, 255}

    for col, panel in enumerate([np.array(img), PALETTE[gt], PALETTE[p0], PALETTE[pb], PALETTE[pl]]):
        ax = axes[row, col]
        ax.imshow(panel)
        ax.axis("off")
        if row == 0:
            ax.set_title(titles[col], fontsize=13, fontweight="bold")
        if col == 0:
            ax.set_title(
                f"{img_id}\nOld:{','.join(VOC_CLASSES[i] for i in o)}\nNew:{','.join(VOC_CLASSES[i] for i in n)}",
                fontsize=9
            )

patches = [
    mpatches.Patch(color=PALETTE[c] / 255.0, label=f"{c}:{VOC_CLASSES[c]}" + (" *" if c >= 16 else ""))
    for c in sorted(all_shown)
]
fig.legend(handles=patches, loc="lower center", ncol=min(len(patches), 8), fontsize=10, frameon=True)
plt.tight_layout(rect=[0, 0.05, 1, 1])

out_dir = Path("/content/drive/MyDrive/ciss_lab/vis_results")
out_dir.mkdir(parents=True, exist_ok=True)
save_path = out_dir / "voc_15-5_basic_vs_lite.png"
plt.savefig(save_path, dpi=180, bbox_inches="tight")
plt.show()
print(f"\n五列终极对比图已保存到云盘: {save_path}")