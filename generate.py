import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os, os.path as osp
from glob import glob
import math
import torch.nn.functional as F

from models import VQVAE, VAR, build_vae_var

ckpt_path = "./local_output/ar-ckpt-last.pth"
vae_ckpt_path = "vae_ch160v4096z32.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only= True)
args_ckpt = ckpt.get("args", {})  # this is args.state_dict() from training
sd_var = ckpt["trainer"]["var_wo_ddp"]  # state dict for VAR

patch_nums = args_ckpt.get("patch_nums", None)
if patch_nums is None:
    pn_str = args_ckpt.get("pn")  # e.g. "1_2_3_4_5_6_8_10_13_16"
    if pn_str:
        patch_nums = tuple(int(x) for x in pn_str.split("_"))
    else:
        raise ValueError("patch_nums/pn not found in ckpt args; can't match model geometry.")

depth = args_ckpt.get("depth", 16)
num_classes = sd_var["class_emb.weight"].shape[0]

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

def valid_class_dirs(root):
    """Return sorted list of class dirs that contain at least 1 image (recursively)."""
    if not osp.isdir(root):
        print(f"[WARN] Not a dir: {root}")
        return []
    out = []
    for name in sorted(os.listdir(root)):
        if name.startswith("."):  # skip hidden/system dirs like .ipynb_checkpoints
            continue
        p = osp.join(root, name)
        if not osp.isdir(p):
            continue
        # does this class folder contain at least one image file?
        imgs = []
        for ext in IMG_EXTS:
            imgs.extend(glob(osp.join(p, f"*{ext}")))
        if len(imgs) == 0:
            print(f"[SKIP] {p} has no images")
            continue
        out.append(name)
    return out

# Adjust these if needed
SRC_ROOT = osp.join("../datasets", "train_png")
TGT_ROOT = osp.join("../datasets", "test_png")
src_classes = valid_class_dirs(SRC_ROOT)
tgt_classes = valid_class_dirs(TGT_ROOT)


print("\n[DEBUG] Source classes (train_png):", len(src_classes), src_classes)
print("[DEBUG] Target classes (test_png):", len(tgt_classes), tgt_classes)
# Consistency check
src_set, tgt_set = set(src_classes), set(tgt_classes)
common = sorted(src_set & tgt_set)
only_src = sorted(src_set - tgt_set)
only_tgt = sorted(tgt_set - src_set)

print("[DEBUG] Common classes:", len(common), common)
if only_src:
    print("[DEBUG][ONLY IN SOURCE]", only_src)
if only_tgt:
    print("[DEBUG][ONLY IN TARGET]", only_tgt)

# Consistency check
src_set, tgt_set = set(src_classes), set(tgt_classes)
common = sorted(src_set & tgt_set)
only_src = sorted(src_set - tgt_set)
only_tgt = sorted(tgt_set - src_set)

# ckpt class count (from the weight shape)
ckpt_class_count = ckpt["trainer"]["var_wo_ddp"]["class_emb.weight"].shape[0]
print(f"[DEBUG] ckpt class_emb rows = {ckpt_class_count}")

# If you want to force num_classes to the checkpoint (safest for loading):
num_classes_for_build = ckpt_class_count - 1
print(f"[DEBUG] Using num_classes_for_build = {num_classes_for_build}")

# Optional assert to catch surprises:
if ckpt_class_count != len(common):
    print("[WARN] ckpt class count != filesystem common class count "
          f"({ckpt_class_count} != {len(common)}). "
          "You can either build with ckpt_class_count (recommended), "
          "or drop class_emb from the state dict before loading.")

num_classes = num_classes_for_build

vae_local, var_wo_ddp = build_vae_var(
    V=4096, Cvae=32, ch=160, share_quant_resi=4,
    device=device, patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16),  # match your training args
    num_classes=num_classes, depth=16, shared_aln=False,
    attn_l2_norm=False, flash_if_available=False, fused_if_available=False,
    init_adaln=False, init_adaln_gamma=1.0, init_head=False, init_std=0.02
)

# VQVAE (same file used during training)
vae_local.load_state_dict(torch.load(vae_ckpt_path, map_location="cpu"), strict=True)

# VAR
missing, unexpected = var_wo_ddp.load_state_dict(sd_var, strict=False)
print("[VAR load] missing:", len(missing), "unexpected:", len(unexpected))

vae_local.to(device).eval()
var_wo_ddp.to(device).eval()

# === 2. Preprocess a source image ===
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

src_img = Image.open("../datasets/train_png/ADI/ADI-AAAFLCLY.png").convert("RGB")
src_tensor = transform(src_img).unsqueeze(0).to(device)


@torch.no_grad()
def _levels_begin_ends(patch_nums):
    """Return [(bg, ed), ...] per scale; each level has n*n tokens."""
    lens = [n*n for n in patch_nums]
    begins = [0]
    for L in lens[:-1]:
        begins.append(begins[-1] + L)
    return list(zip(begins, [b + l for b, l in zip(begins, lens)]))

def _split_levels(BL, lens):
    """Split a [B, L] tensor into a list of [B, Li] per level."""
    return list(torch.split(BL, lens, dim=1))

def _top_k_top_p_filtering(logits, top_k=0, top_p=0.0):
    """Filter logits for nucleus sampling."""
    if top_k > 0:
        v, _ = torch.topk(logits, top_k)
        min_v = v[..., -1, None]
        logits = torch.where(logits < min_v, torch.full_like(logits, -1e9), logits)
    if top_p > 0.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        mask = cum > top_p
        # shift right to keep the first above-threshold
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sorted_logits = torch.where(mask, torch.full_like(sorted_logits, -1e9), sorted_logits)
        # unsort
        unsorted = torch.empty_like(sorted_logits).scatter_(-1, sorted_idx, sorted_logits)
        logits = unsorted
    return logits

@torch.no_grad()
def sample_with_source_guidance(
    vae, var, src_tensor, label_B,
    patch_nums,
    keep_levels=3,              # how many coarse scales to lock from source
    top_k=900, top_p=0.95,      # sampling params similar to VAR readme
    temperature=1.0,            # optional
):
    """
    1) Encode source -> indices per level (idx_Bl).
    2) Lock first `keep_levels` worth of tokens.
    3) AR-sample the remaining tokens (fine detail) with class conditioning.
    4) Decode to image.
    """
    B = src_tensor.size(0)
    assert B == label_B.size(0), "Batch size mismatch."

    # --- 1) Source -> indices (per level) ---
    src_idx_Bl = vae.img_to_idxBl(src_tensor)            # list of [B, Li]
    level_lens = [x.shape[1] for x in src_idx_Bl]        # Li = n_i^2
    begin_ends = _levels_begin_ends(patch_nums)          # [(bg,ed),...]
    L = sum(level_lens)
    src_BL = torch.cat(src_idx_Bl, dim=1)                # [B, L]

    # --- 2) Initialize generated indices ---
    gen_BL = src_BL.clone()
    keep_levels = max(0, min(keep_levels, len(patch_nums)))
    ed_keep = begin_ends[keep_levels-1][1] if keep_levels > 0 else 0

    # Zero-out tokens to be sampled (fine levels)
    if ed_keep < L:
        gen_BL[:, ed_keep:] = 0  # placeholder; masked by AR anyway

    # --- 3) AR sampling for fine tokens only ---
    for t in range(ed_keep, L):
        # make per-level list from current prefix
        cur_Bl_list = _split_levels(gen_BL, level_lens)
        # teacher-forcing style continuous inputs for transformer
        x_BLC = vae.quantize.idxBl_to_var_input(cur_Bl_list)  # [B, L, C]
        # forward to get logits for all positions
        logits_BLV = var(label_B, x_BLC)                      # [B, L, V]
        logits = logits_BLV[:, t, :] / max(temperature, 1e-8) # [B, V]

        # nucleus/top-k sampling
        logits = _top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
        probs = F.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1).squeeze(1)  # [B]

        # write back chosen token at position t
        gen_BL[:, t] = next_tok

        # --- 4) Decode VQ tokens -> image ---
        # split concatenated [B, L] back to per-level [B, Li]
        gen_Bl_list = _split_levels(gen_BL, level_lens)   # list of [B, Li]

        # Most VAR/VQVAE builds provide the inverse of img_to_idxBl:
        # returns image in [-1, 1]
        out_B3HW = vae.idxBl_to_img(gen_Bl_list, same_shape = True, last_one= True)
        out_B3HW = (out_B3HW.clamp(-1, 1) + 1) / 2
    return gen_BL, out_B3HW

# Encode your chosen source image already in src_tensor
# Get its class label id (e.g., ADI=0)
label_B = torch.tensor([0], device=device) 

gen_idx_BL, gen_img = sample_with_source_guidance(
    vae=vae_local,
    var=var_wo_ddp.eval(),
    src_tensor=src_tensor,
    label_B=label_B,
    patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
    keep_levels=3,          # try 2..4; higher = more structure, less style change
    top_k=900, top_p=0.95,
    temperature=1.0,
)

# Save / show
out = transforms.ToPILImage()(gen_img.squeeze(0).cpu())
out.save("gen_target_style.png")
plt.subplot(1,2,1); plt.imshow(src_img); plt.title("Source (H&E)")
plt.subplot(1,2,2); plt.imshow(out);     plt.title("Source-guided VAR")
plt.tight_layout(); plt.show()
