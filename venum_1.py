import numpy as np
import torch
import json
import ssl
import urllib.request
import warnings
import gc
import os
import re
import tempfile
from pathlib import Path

import clip
import cv2
import pytesseract
import requests
from PIL import Image
from difflib import SequenceMatcher
from sklearn.metrics.pairwise import cosine_similarity
import torchvision.transforms as transforms

try:
    import kornia.feature as KF
    LOFTR_AVAILABLE = True
except ImportError:
    LOFTR_AVAILABLE = False
    warnings.warn(
        "kornia not installed — LoFTR unavailable, using AKAZE fallback.\n"
        "  Install: pip install kornia==0.7.3",
        RuntimeWarning, stacklevel=1
    )
try:
    from rembg import remove as _rembg_remove
    REMBG_AVAILABLE = True
    print("rembg loaded — deep background removal active.")
except ImportError:
    REMBG_AVAILABLE = False
    warnings.warn(
        "rembg not installed — using heuristic foreground mask only.\n"
        "  For best cross-platform accuracy: pip install rembg onnxruntime",
        RuntimeWarning, stacklevel=1
    )
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42

MATCH_THRESHOLD = 75  

MODEL_VERSION = "v6-xplatform"

Wc_ = 0.25  
Ws_ = 0.45   
Wd_ = 0.20   
Wp_ = 0.10   
STRUCTURE_GATE     = 78.0
COLOR_VARIANT_GATE = 62.0

Wc = 0.20   # color / luminance
Ws = 0.55   # structure — dominant signal for cross-platform
Wd = 0.25   # design
SAT_THRESHOLD      = 45
SAT_BORDERLINE_LOW = 15   # 15-45 → blended A+B (wider borderline zone)

W_HUE_HIST    = 0.30   # reduced: less reliable under different grading
W_DOMINANT    = 0.25
W_HUE_PEAK    = 0.18
W_SAT_DIFF    = 0.12
W_DOM_LAB_NORM = 0.15  # normalised-image dominant LAB (see _sig_normalised_lab)

W_LUM_HIST    = 0.40
W_LUM_SPATIAL = 0.20
W_LUM_RATIO   = 0.30
W_LUM_CONTRAST= 0.10

HUE_HIST_GATE_THRESHOLD = 55   # loosened from 65 (platform grading shifts hue hist)
HUE_HIST_GATE_CAP       = 50
LUM_GATE_THRESHOLD      = 42   # loosened from 48
LUM_GATE_CAP            = 52

COLOR_MIN_WEIGHT = 0.25   # reduced: min-blend too punitive cross-platform

W_DINO       = 0.15
W_CLIP       = 0.10
W_DINO_PATCH_W = 0.38   # main cross-platform signal
W_DINO_COV_W   = 0.37   # permutation-invariant surface signature
W_SILHOUETTE = 0.00
W_LOFTR      = 0.30   # reduced from 0.45
W_LBP        = 0.55   # increased from 0.40
W_LOGO       = 0.15

LOFTR_CONF_THRESHOLD  = 0.65   # more permissive for cross-platform
LOFTR_MATCH_SCALE_MIN = 15     # fewer matches expected cross-platform
LOFTR_MATCH_SCALE_MAX = 500
AKAZE_RATIO_THRESH    = 0.82   # more permissive

def _load_loftr_safe():

    if not LOFTR_AVAILABLE:
        return None

    LOFTR_URLS = [
        "https://github.com/zju3dv/LoFTR/releases/download/v1.0/outdoor_ds.ckpt",
        "http://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt",
    ]
    CACHE_DIR  = Path(torch.hub.get_dir()) / "checkpoints"
    CACHE_FILE = CACHE_DIR / "loftr_indoor.ckpt"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Fast path: weights already cached
    if CACHE_FILE.exists():
        print(f"LoFTR weights found in cache: {CACHE_FILE}")
        matcher = KF.LoFTR(pretrained=None).to(DEVICE).eval()
        state   = torch.load(str(CACHE_FILE),
                             map_location="cpu",
                             weights_only=False)
        # kornia checkpoint may be wrapped under a 'state_dict' key
        sd = state.get("state_dict", state)
        matcher.load_state_dict(sd)
        return matcher

    # ── Step 1: try kornia's built-in loader (works when SSL is fine) ─
    try:
        print("Loading LoFTR (outdoor) — standard path...")
        matcher = KF.LoFTR(pretrained="indoor").to(DEVICE).eval()
        print("LoFTR loaded successfully.")
        return matcher
    except Exception as e:
        is_network = any(k in str(e).lower()
                         for k in ("ssl", "certificate", "urlopen",
                                   "connection", "network", "timeout"))
        if not is_network:
            raise   # not a network error — let it bubble up
        print(f"  Standard load failed ({type(e).__name__}: "
              f"{str(e)[:80]})\n  Trying SSL-bypass download...")

    # ── Step 2: SSL-bypass manual download, try each mirror ──────────
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode    = ssl.CERT_NONE

    last_err = None
    for mirror_url in LOFTR_URLS:
        print(f"  Trying mirror: {mirror_url}")
        try:
            req = urllib.request.Request(
                mirror_url,
                headers={"User-Agent": "Mozilla/5.0 (compatible)"}
            )
            with urllib.request.urlopen(req, context=ssl_ctx,
                                        timeout=180) as resp:
                total   = int(resp.headers.get("Content-Length", 0))
                written = 0
                with open(str(CACHE_FILE), "wb") as fh:
                    while True:
                        chunk_data = resp.read(1 << 20)   # 1 MB
                        if not chunk_data:
                            break
                        fh.write(chunk_data)
                        written += len(chunk_data)
                        if total:
                            print(f"\r    {written/total*100:.1f}% "
                                  f"({written//1048576} MB / "
                                  f"{total//1048576} MB)   ",
                                  end="", flush=True)
            print(f"\n  Downloaded to {CACHE_FILE}")
            last_err = None
            break   # success — stop trying mirrors

        except Exception as mirror_err:
            last_err = mirror_err
            # Remove partial file before trying next mirror
            if CACHE_FILE.exists():
                CACHE_FILE.unlink()
            print(f"\n  Mirror failed: {mirror_err}")

    if last_err is not None:
        warnings.warn(
            f"All LoFTR mirrors failed. Last error: {last_err}\n"
            "  Falling back to AKAZE keypoint matching.\n"
            "  To fix manually, download the weights file from:\n"
            "    https://github.com/zju3dv/LoFTR/releases/download/v1.0/outdoor_ds.ckpt\n"
            f"  and place it at: {CACHE_FILE}",
            RuntimeWarning, stacklevel=1
        )
        return None

    # Load from freshly downloaded cache
    matcher = KF.LoFTR(pretrained=None).to(DEVICE).eval()
    state   = torch.load(str(CACHE_FILE),
                         map_location="cpu",
                         weights_only=False)
    sd = state.get("state_dict", state)
    matcher.load_state_dict(sd)
    print("LoFTR loaded successfully (SSL bypass).")
    return matcher

print("Loading CLIP ViT-L/14...")
_orig_ssl = ssl._create_default_https_context
ssl._create_default_https_context = ssl._create_unverified_context
try:
    clip_model, clip_preprocess = clip.load("ViT-L/14", device=DEVICE)
finally:
    ssl._create_default_https_context = _orig_ssl
clip_model.eval()
print("CLIP loaded.")

print("Loading DINOv2 ViT-L/14...")
_orig_ssl = ssl._create_default_https_context
ssl._create_default_https_context = ssl._create_unverified_context
try:
    dino_model = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vitl14"
    ).to(DEVICE).eval()
finally:
    ssl._create_default_https_context = _orig_ssl   # always restore
print("DINOv2 loaded.")

loftr_matcher = _load_loftr_safe()
if loftr_matcher is None:
    LOFTR_AVAILABLE = False   # ensure design_dimension uses AKAZE
    print("LoFTR unavailable — AKAZE fallback active.")

dino_transform = transforms.Compose([
    transforms.Resize((518, 518)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

loftr_transform = transforms.Compose([
    transforms.Resize((480, 640)),
    transforms.Grayscale(),
    transforms.ToTensor(),
])

def _remove_background(img: Image.Image) -> Image.Image:

    if REMBG_AVAILABLE:
        try:
            result = _rembg_remove(img)
            white = Image.new("RGBA", result.size, (255, 255, 255, 255))
            white.paste(result, mask=result.split()[3])
            return white.convert("RGB")
        except Exception:
            pass 

    arr  = np.array(img.copy().resize((img.width, img.height)))
    mask = _foreground_mask(arr)
    out  = np.full_like(arr, 255)
    out[mask] = arr[mask]
    return Image.fromarray(out)


def _platform_normalise(img: Image.Image) -> Image.Image:
    arr = np.array(img.copy().resize((512, 512))).astype(np.uint8)

    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    out = np.zeros_like(arr, dtype=np.float32)
    for c in range(3):
        ch = arr[:, :, c].astype(np.float32)
        lo, hi = np.percentile(ch, 2), np.percentile(ch, 98)
        if hi - lo > 10:
            out[:, :, c] = np.clip((ch - lo) / (hi - lo) * 255.0, 0, 255)
        else:
            out[:, :, c] = ch
    arr = out.astype(np.uint8)

    lab2 = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
    for ch_idx in [1, 2]:
        mean_val = lab2[:, :, ch_idx].mean()
        shift    = 128.0 - mean_val
        if abs(shift) <= 8:
            lab2[:, :, ch_idx] = np.clip(lab2[:, :, ch_idx] + shift, 0, 255)
    arr = cv2.cvtColor(lab2.astype(np.uint8), cv2.COLOR_LAB2RGB)

    return Image.fromarray(arr)

def _l2_norm(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)

def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.reshape(1, -1), b.reshape(1, -1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip(cosine_similarity(a, b)[0][0], 0.0, 1.0)) * 100.0

def _weighted_geomean(scores: list, weights: list) -> float:
    assert abs(sum(weights) - 1.0) < 1e-5
    log_sum = sum(w * np.log(max(s, 0.01) / 100.0)
                  for s, w in zip(scores, weights))
    return float(np.clip(np.exp(log_sum) * 100.0, 0.0, 100.0))

def _minblend(signals: list, weights: list) -> float:
    wm = sum(s * w for s, w in zip(signals, weights))
    return float(min(signals) * COLOR_MIN_WEIGHT + wm * (1.0 - COLOR_MIN_WEIGHT))

_CATEGORIES = [
    "boxing gloves",
    "MMA gloves or sparring gloves",
    "shin guards or leg pads",
    "headgear or boxing helmet",
    "jacket or hoodie or sweatshirt",
    "shorts or fight shorts",
    "t-shirt or rashguard",
    "shoes or sneakers or boots",
    "bag or backpack",
    "belt or accessories",
    "pants or leggings or tights",
]

with torch.no_grad():
    _cat_tokens  = clip.tokenize([f"a photo of {c}" for c in _CATEGORIES]).to(DEVICE)
    _cat_feats   = clip_model.encode_text(_cat_tokens).float()
    _cat_feats   = _cat_feats / _cat_feats.norm(dim=-1, keepdim=True)


def _clip_category(img: "Image.Image") -> int:
    """Return the index of the best-matching category for this image."""
    t = clip_preprocess(img.copy()).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        img_feat = clip_model.encode_image(t).float()
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        sims     = (img_feat @ _cat_feats.T).squeeze(0)
    del t, img_feat
    if DEVICE == "cuda": torch.cuda.empty_cache()
    return int(sims.argmax().item())


def validate_category(img1: "Image.Image", img2: "Image.Image") -> tuple:
    """
    Return (ok, idx1, idx2, cat1, cat2).
    ok=False means the two images belong to different product categories
    and should be treated as non-matching regardless of visual similarity.

    Special case: "boxing gloves" and "MMA gloves or sparring gloves" are
    treated as distinct categories so open-finger vs full-finger gloves are
    never confused.
    """
    idx1 = _clip_category(img1)
    idx2 = _clip_category(img2)
    cat1 = _CATEGORIES[idx1]
    cat2 = _CATEGORIES[idx2]

    # Exact match → always OK
    if idx1 == idx2:
        return True, idx1, idx2, cat1, cat2

    # Sleeve-length variants of rashguard/t-shirt → same category, OK
    # (both map to the same label so this is already handled above)

    # Boxing gloves vs MMA gloves are *different* categories
    _GLOVE_CATS = {"boxing gloves", "MMA gloves or sparring gloves"}
    if cat1 in _GLOVE_CATS and cat2 in _GLOVE_CATS:
        # one is boxing, the other is MMA — flag as mismatch
        return False, idx1, idx2, cat1, cat2

    # General cross-category mismatch
    return False, idx1, idx2, cat1, cat2


_BRANDS = [
    "Venum",
    "Nike", "Adidas", "Under Armour", "Reebok", "Puma",
    "Hayabusa", "Everlast", "Fairtex", "Twins Special",
    "Title Boxing", "Cleto Reyes", "Grant", "Winning",
    "RDX", "UFC", "Bad Boy", "Tatami",
    "other brand",
]

with torch.no_grad():
    _brand_tokens = clip.tokenize(
        [f"a photo of a {b} branded product" for b in _BRANDS]
    ).to(DEVICE)
    _brand_feats  = clip_model.encode_text(_brand_tokens).float()
    _brand_feats  = _brand_feats / _brand_feats.norm(dim=-1, keepdim=True)


def _clip_brand(img: "Image.Image") -> int:
    t = clip_preprocess(img.copy()).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        img_feat = clip_model.encode_image(t).float()
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        sims     = (img_feat @ _brand_feats.T).squeeze(0)
    del t, img_feat
    if DEVICE == "cuda": torch.cuda.empty_cache()
    return int(sims.argmax().item())


def validate_brand(img1: "Image.Image", img2: "Image.Image") -> tuple:
    """
    Return (ok, idx1, idx2, brand1, brand2).
    ok=False when both images clearly show *different* brand logos.

    We only reject when both images have a high-confidence brand prediction
    AND those predictions differ.  If either image is ambiguous (predicted as
    'other brand') we give the benefit of the doubt and pass validation —
    OCR / keypoint matching downstream will handle logo differences.
    """
    idx1 = _clip_brand(img1)
    idx2 = _clip_brand(img2)
    brand1 = _BRANDS[idx1]
    brand2 = _BRANDS[idx2]

    # Same brand (or both ambiguous) → OK
    if idx1 == idx2:
        return True, idx1, idx2, brand1, brand2

    _AMBIGUOUS = "other brand"

    # If either side is ambiguous, don't hard-reject on brand alone
    if brand1 == _AMBIGUOUS or brand2 == _AMBIGUOUS:
        return True, idx1, idx2, brand1, brand2

    # Both sides have a clear but *different* brand prediction → mismatch
    return False, idx1, idx2, brand1, brand2

def _foreground_mask(arr_rgb: np.ndarray) -> np.ndarray:
    lab    = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L      = lab[:, :, 0]
    chroma = np.sqrt((lab[:, :, 1] - 128)**2 + (lab[:, :, 2] - 128)**2)
    hsv    = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2HSV)
    S      = hsv[:, :, 1].astype(np.float32)
    is_grey = S.mean() < SAT_THRESHOLD
    sat_cut = 8 if is_grey else 22
    bg = ((L > 192) & (chroma < 22)) | (L < 18) | (S < sat_cut) 
    fg = (~bg).astype(np.uint8)
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k1)
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.dilate(fg, k2, iterations=1)
    return fg.astype(bool)

def _get_fg_pixels(img: Image.Image, size: int = 256):
    arr  = np.array(img.copy().resize((size, size)))
    mask = _foreground_mask(arr)
    fg   = arr[mask]
    if len(fg) < 200:
        fg = arr.reshape(-1, 3)
    lab = cv2.cvtColor(
        fg.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB
    ).reshape(-1, 3).astype(np.float32)
    return fg, lab

def _image_saturation(img: Image.Image, size: int = 128) -> float:
    arr  = np.array(img.copy().resize((size, size)))
    mask = _foreground_mask(arr)
    fg   = arr[mask]
    if len(fg) < 50:
        fg = arr.reshape(-1, 3)
    hsv = cv2.cvtColor(
        fg.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV
    ).reshape(-1, 3)
    return float(hsv[:, 1].mean())

def _get_chroma_pixels(img: Image.Image,
                       sat_min: int = 60,
                       val_min: int = 55) -> np.ndarray:

    fg_rgb, _ = _get_fg_pixels(img, size=256)
    hsv = cv2.cvtColor(
        fg_rgb.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV
    ).reshape(-1, 3)
    mask = (hsv[:, 1] >= sat_min) & (hsv[:, 2] >= val_min)
    chroma = fg_rgb[mask]
    if len(chroma) < 30:
        mask = hsv[:, 1] >= sat_min
        chroma = fg_rgb[mask]
    return chroma if len(chroma) >= 30 else None


def _sig_chroma_hue_histogram(img1, img2) -> float:
  
    def chroma_hue_hist(img):
        c = _get_chroma_pixels(img)  
        if c is None:
            return None
        hsv = cv2.cvtColor(
            c.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV
        ).reshape(-1, 3).astype(np.float32)
        h_chan = hsv[:, 0].reshape(-1, 1)
        s_chan = hsv[:, 1].reshape(-1, 1)
        hh = cv2.calcHist([h_chan], [0], None, [180], [0, 180])
        sh = cv2.calcHist([s_chan], [0], None, [64],  [0, 256])
        cv2.normalize(hh, hh); cv2.normalize(sh, sh)
        return np.concatenate([hh.flatten()*0.85, sh.flatten()*0.15]).astype(np.float32)

    h1 = chroma_hue_hist(img1)
    h2 = chroma_hue_hist(img2)

    if h1 is None and h2 is None:
        return 80.0   # both achromatic: consistent, not a color mismatch
    if h1 is None or h2 is None:
        return 20.0   # one chromatic, one not: clearly different

    bhat = cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)
    return float(100.0 * (1.0 - np.clip(bhat, 0.0, 1.0)))


def _sig_dominant_chroma_color(img1, img2) -> float:
  
    def dominant_lab(img):
        c = _get_chroma_pixels(img)  # sat_min=60, val_min=55
        if c is None:
            return None
        lab = cv2.cvtColor(
            c.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB
        ).reshape(-1, 3).astype(np.float32)
        # Mean of all vivid chroma pixels — angle-invariant.
        # K-means largest-cluster changes with angle; mean does not.
        return lab.mean(axis=0)   # shape (3,) LAB

    d1 = dominant_lab(img1)
    d2 = dominant_lab(img2)

    if d1 is None and d2 is None:
        return 80.0
    if d1 is None or d2 is None:
        return 15.0   # one has color accent, other doesn't

    dist  = float(np.linalg.norm(d1 - d2))
    # LAB distance: same color ≈ 0-15, similar ≈ 15-35, different ≈ 50-120
    score = 100.0 * (1.0 - np.clip(dist / 80.0, 0.0, 1.0))
    return float(score)


def _sig_hue_peak_distance(img1, img2):
   
    def hue_peak(img):
        c = _get_chroma_pixels(img)
        if c is None:
            return None, None
        hsv = cv2.cvtColor(
            c.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV
        ).reshape(-1, 3).astype(np.float32)
        h_chan = hsv[:, 0].reshape(-1, 1)
        hist = cv2.calcHist([h_chan], [0], None, [180], [0, 180]).flatten()
        kernel      = np.array([1,2,4,6,8,6,4,2,1], dtype=np.float32)
        kernel     /= kernel.sum()
        hist_smooth = np.convolve(hist, kernel, mode='same')
        peak_bin = int(np.argmax(hist_smooth))
        return peak_bin, hist / (hist.sum() + 1e-8)

    p1, h1 = hue_peak(img1)
    p2, h2 = hue_peak(img2)

    if p1 is None and p2 is None:
        return 80.0, -1, -1  
    if p1 is None or p2 is None:
        return 20.0, p1 or -1, p2 or -1  

    diff = abs(p1 - p2)
    circ_dist = min(diff, 180 - diff)  
    score = 100.0 * (1.0 - np.clip(circ_dist / 90.0, 0.0, 1.0))
    return float(score), p1, p2


def _sig_saturation_similarity(img1: "Image.Image", img2: "Image.Image") -> float:
   
    def mean_chroma_sat(img):
        c = _get_chroma_pixels(img) 
        if c is None:
            return None
        hsv = cv2.cvtColor(
            c.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV
        ).reshape(-1, 3)
        return float(hsv[:, 1].mean())  

    s1 = mean_chroma_sat(img1)
    s2 = mean_chroma_sat(img2)

    if s1 is None and s2 is None:
        return 80.0   
    if s1 is None or s2 is None:
        return 30.0   

    diff  = abs(s1 - s2)
    score = 100.0 * (1.0 - np.clip(diff / 120.0, 0.0, 1.0))
    return float(score)


def _sig_dominant_lab_color(img1, img2) -> float:
    def mean_fg_lab(img):
        arr  = np.array(img.copy().resize((256, 256)))
        mask = _foreground_mask(arr)
        fg   = arr[mask]
        if len(fg) < 100:
            fg = arr.reshape(-1, 3)
        lab = cv2.cvtColor(
            fg.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB
        ).reshape(-1, 3).astype(np.float32)
        return lab.mean(axis=0) 

    lab1 = mean_fg_lab(img1)
    lab2 = mean_fg_lab(img2)
    diff_L = abs(lab1[0] - lab2[0])   
    diff_a = abs(lab1[1] - lab2[1])  
    diff_b = abs(lab1[2] - lab2[2])

    score_L = 100.0 * (1.0 - np.clip(diff_L / 50.0, 0.0, 1.0))
    score_C = 100.0 * (1.0 - np.clip(np.sqrt(diff_a**2 + diff_b**2) / 50.0, 0.0, 1.0))

    return float(score_L * 0.55 + score_C * 0.45)


def _sig_normalised_lab_color(img1, img2) -> float:
    n1 = _platform_normalise(img1)
    n2 = _platform_normalise(img2)
    return _sig_dominant_lab_color(n1, n2)


def _sig_luminance_ratio(img1, img2) -> float:
    def brightness_fracs(img):
        arr  = np.array(img.copy().resize((256, 256)))
        mask = _foreground_mask(arr)
        fg   = arr[mask]
        if len(fg) < 100:
            fg = arr.reshape(-1, 3)
        gray = cv2.cvtColor(
            fg.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2GRAY
        ).flatten().astype(np.float32)
        n = len(gray)
        dark   = (gray <  85).sum() / n
        bright = (gray > 170).sum() / n
        mid    = 1.0 - dark - bright
        return np.array([dark, mid, bright], dtype=np.float32)

    f1 = brightness_fracs(img1)
    f2 = brightness_fracs(img2)
    dist = float(np.abs(f1 - f2).sum())
    return float(100.0 * (1.0 - np.clip(dist / 1.2, 0.0, 1.0)))


def color_dimension_path_a(img1, img2):
    s_hue_hist           = _sig_chroma_hue_histogram(img1, img2)
    s_dominant           = _sig_dominant_chroma_color(img1, img2)
    s_peak, peak1, peak2 = _sig_hue_peak_distance(img1, img2)
    s_sat                = _sig_saturation_similarity(img1, img2)
    s_dom_lab            = _sig_dominant_lab_color(img1, img2)
    s_lum_ratio          = _sig_luminance_ratio(img1, img2)
    s_dom_lab_norm       = _sig_normalised_lab_color(img1, img2)  

   
    W_HUE_H    = 0.20
    W_DOM_C    = 0.15
    W_PEAK     = 0.10
    W_SAT      = 0.08
    W_DOM_L    = 0.18
    W_LUM_R    = 0.12
    W_DOM_NORM = 0.17  
    score = _minblend(
        [s_hue_hist, s_dominant, s_peak, s_sat, s_dom_lab, s_lum_ratio, s_dom_lab_norm],
        [W_HUE_H,   W_DOM_C,   W_PEAK, W_SAT, W_DOM_L,   W_LUM_R,     W_DOM_NORM]
    )
    return float(score), {
        "path":                   "A_color",
        "chroma_hue_histogram":   round(s_hue_hist,      2),
        "dominant_chroma":        round(s_dominant,      2),
        "hue_peak_distance":      round(s_peak,          2),
        "saturation_similarity":  round(s_sat,           2),
        "dominant_lab":           round(s_dom_lab,       2),
        "luminance_ratio":        round(s_lum_ratio,     2),
        "dominant_lab_normalised":round(s_dom_lab_norm,  2),
        "hue_peak_img1":          peak1,
        "hue_peak_img2":          peak2,
        "aggregate":              round(score, 2),
    }, s_hue_hist

def _fg_luminance(img, size: int = 256) -> np.ndarray:
    arr  = np.array(img.copy().resize((size, size)))
    mask = _foreground_mask(arr)
    L    = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 0]
    fg_L = L[mask]
    return fg_L if len(fg_L) >= 100 else L.flatten()

def _sig_lum_histogram(img1, img2) -> float:
    def lum_hist(img):
        L = _fg_luminance(img).reshape(-1, 1).astype(np.float32)
        h = cv2.calcHist([L], [0], None, [64], [0, 256])
        cv2.normalize(h, h); return h.flatten()
    bhat = cv2.compareHist(lum_hist(img1), lum_hist(img2), cv2.HISTCMP_BHATTACHARYYA)
    return float(100.0 * (1.0 - np.clip(bhat, 0.0, 1.0)))

def _sig_lum_spatial(img1, img2, grid: int = 8) -> float:
    
    def sorted_lum_profile(img):
        L = _fg_luminance(img)
        # 32-bin histogram of luminance values — position-independent
        h, _ = np.histogram(L, bins=32, range=(0, 255))
        h    = h.astype(np.float32)
        h   /= h.sum() + 1e-8
        return h
    h1 = sorted_lum_profile(img1)
    h2 = sorted_lum_profile(img2)
    bhat = cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)
    return float(100.0 * (1.0 - np.clip(bhat, 0.0, 1.0)))

def _sig_lum_ratio(img1, img2) -> float:
    def qfracs(img):
        L    = _fg_luminance(img)
        bins = [0, 64, 128, 192, 256]
        h    = np.array([((L>=bins[i])&(L<bins[i+1])).sum()
                         for i in range(4)], dtype=np.float32)
        h   /= h.sum() + 1e-8; return h
    return float(100.0 * (1.0 - np.clip(np.abs(qfracs(img1)-qfracs(img2)).sum()/1.2, 0.0, 1.0)))


def _sig_dominant_brightness(img1, img2) -> float:
    def bright_dominance(img):
        arr  = np.array(img.copy().resize((512, 512)))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
        dark_px   = float((gray < 80).mean())
        bright_px = float((gray > 175).mean())
        fg_extreme = dark_px + bright_px
        return bright_px / (fg_extreme + 1e-8)

    bd1 = bright_dominance(img1)
    bd2 = bright_dominance(img2)
    return float(100.0 * (1.0 - np.clip(abs(bd1 - bd2) / 0.25, 0.0, 1.0)))

def _sig_lum_contrast(img1, img2) -> float:
    c1, c2 = float(_fg_luminance(img1).std()), float(_fg_luminance(img2).std())
    return float(100.0 * (1.0 - np.clip(abs(c1-c2)/80.0, 0.0, 1.0)))

def color_dimension_path_b(img1, img2):
    s_hist       = _sig_lum_histogram(img1, img2)
    s_spatial    = _sig_lum_spatial(img1, img2)
    s_ratio      = _sig_lum_ratio(img1, img2)
    s_contrast   = _sig_lum_contrast(img1, img2)
    s_brightness = _sig_dominant_brightness(img1, img2)  
    score = _minblend(
        [s_hist, s_spatial, s_ratio, s_contrast, s_brightness],
        [0.20,    0.10,      0.10,    0.15,        0.45]
    )
    return float(score), {
        "path":               "B_luminance",
        "lum_histogram":      round(s_hist,       2),
        "lum_spatial":        round(s_spatial,    2),
        "lum_ratio":          round(s_ratio,      2),
        "lum_contrast":       round(s_contrast,   2),
        "dominant_brightness":round(s_brightness, 2),
        "aggregate":          round(score,        2),
    }, s_ratio

def color_dimension(img1: "Image.Image", img2: "Image.Image"):
    
    sat1, sat2 = _image_saturation(img1), _image_saturation(img2)
    c1 = sat1 > SAT_THRESHOLD
    c2 = sat2 > SAT_THRESHOLD
    b1 = SAT_BORDERLINE_LOW <= sat1 <= SAT_THRESHOLD  
    b2 = SAT_BORDERLINE_LOW <= sat2 <= SAT_THRESHOLD

    if c1 and c2:
        score, detail, gate_val = color_dimension_path_a(img1, img2)
        g_thr, g_cap, mixed = HUE_HIST_GATE_THRESHOLD, HUE_HIST_GATE_CAP, False

    elif (not c1) and (not c2) and (not b1) and (not b2):
        score, detail, gate_val = color_dimension_path_b(img1, img2)
        g_thr, g_cap, mixed = LUM_GATE_THRESHOLD, LUM_GATE_CAP, False

    elif (b1 or c1) and (b2 or c2):
        score_a, detail_a, gate_a = color_dimension_path_a(img1, img2)
        score_b, detail_b, gate_b = color_dimension_path_b(img1, img2)

        def _chroma_count(img):
            c = _get_chroma_pixels(img)
            return len(c) if c is not None else 0
        n_chroma = (_chroma_count(img1) + _chroma_count(img2)) / 2.0
        
        alpha_a = float(np.clip((n_chroma - 100.0) / 900.0, 0.0, 1.0)) * 0.60 + 0.10
        alpha_b = 1.0 - alpha_a

        score    = score_a * alpha_a + score_b * alpha_b
        gate_val = gate_a  * alpha_a + gate_b  * alpha_b
        detail   = {
            "path":           "AB_blended",
            "path_a_score":   round(score_a, 2),
            "path_b_score":   round(score_b, 2),
            "alpha_a":        round(alpha_a, 3),
            "alpha_b":        round(alpha_b, 3),
            "chroma_px_mean": round(n_chroma, 0),
            "aggregate":      round(score, 2),
        }
        g_thr = HUE_HIST_GATE_THRESHOLD * alpha_a + LUM_GATE_THRESHOLD * alpha_b
        g_cap = HUE_HIST_GATE_CAP       * alpha_a + LUM_GATE_CAP       * alpha_b
        mixed = False

    else:
        score, detail, gate_val = color_dimension_path_a(img1, img2)
        score = score * 0.75
        detail["aggregate"] = round(score, 2)
        detail["note"] = "mixed_color_grey_penalty"
        g_thr, g_cap, mixed = HUE_HIST_GATE_THRESHOLD, HUE_HIST_GATE_CAP, True

    detail["sat_img1"]      = round(sat1, 1)
    detail["sat_img2"]      = round(sat2, 1)
    detail["mixed_penalty"] = mixed
    return float(score), detail, gate_val, g_thr, g_cap

def _dino_feat(img) -> np.ndarray:
    t = dino_transform(img.copy()).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        f = _l2_norm(dino_model(t))
    feat = f.cpu().numpy(); del t, f
    if DEVICE == "cuda": torch.cuda.empty_cache()
    return feat

def _clip_feat(img) -> np.ndarray:
    t = clip_preprocess(img.copy()).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        f = _l2_norm(clip_model.encode_image(t))
    feat = f.cpu().numpy(); del t, f
    if DEVICE == "cuda": torch.cuda.empty_cache()
    return feat

def _silhouette_dice(img1, img2) -> float:
    def m(img):
        return _foreground_mask(np.array(img.copy().resize((128, 128))))
    m1, m2 = m(img1), m(img2)
    inter  = np.logical_and(m1, m2).sum()
    total  = m1.sum() + m2.sum()
    if total == 0: return 60.0
    return float(np.clip(2.0 * inter / total * 100.0, 0.0, 100.0))

def _dino_patch_feat(img) -> np.ndarray:
    t = dino_transform(img.copy()).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feats = dino_model.get_intermediate_layers(t, n=1)[0]  # (1, N+1, D)
        patch_tokens = feats[0, 1:, :]   # drop CLS, shape (N, D)
        patch_tokens = patch_tokens / patch_tokens.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        mean_feat = patch_tokens.mean(dim=0)
        std_feat  = patch_tokens.std(dim=0)
        feat = torch.cat([mean_feat, std_feat], dim=0)
    result = feat.cpu().numpy()
    del t, feats, patch_tokens, feat
    if DEVICE == "cuda": torch.cuda.empty_cache()
    return result

def _dino_patch_covariance(img) -> np.ndarray:
    t = dino_transform(img.copy()).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feats = dino_model.get_intermediate_layers(t, n=1)[0]
        patches = feats[0, 1:, :].float()   
        patches = patches / patches.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        mean_feat = patches.mean(dim=0)          
        std_feat  = patches.std(dim=0)           

        centred = patches - mean_feat.unsqueeze(0)   
        try:
            _, S, _ = torch.linalg.svd(centred, full_matrices=False)
            S_norm = S[:32] / (S[0].clamp(min=1e-8))
        except Exception:
            S_norm = torch.zeros(32, device=DEVICE)

        feat = torch.cat([mean_feat, std_feat, S_norm], dim=0)
    result = feat.cpu().numpy().astype(np.float32)
    del t, feats, patches, feat
    if DEVICE == "cuda": torch.cuda.empty_cache()
    return result

def _texture_diagnostic_features(img) -> dict:
    SIZE = 512  
    arr  = np.array(img.copy().resize((SIZE, SIZE)))
    mask = _foreground_mask(arr)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.uint8)
    gray_bg0 = gray.copy(); gray_bg0[~mask] = 0

    from skimage.feature import graycomatrix, graycoprops
    gray_q = (gray_bg0 // 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_q, distances=[1, 2, 4],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=32, symmetric=True, normed=True
    )
    contrast    = float(graycoprops(glcm, 'contrast').mean())
    homogeneity = float(graycoprops(glcm, 'homogeneity').mean())
    energy      = float(graycoprops(glcm, 'energy').mean())
    correlation = float(graycoprops(glcm, 'correlation').mean())

    gray_f = gray.astype(np.float32)
    gray_f[~mask] = float(gray_f[mask].mean()) if mask.sum() > 0 else 0.0
    ps = 32
    patch_vars = []
    for y in range(0, SIZE - ps, ps):
        for x in range(0, SIZE - ps, ps):
            patch_mask = mask[y:y+ps, x:x+ps]
            if patch_mask.sum() > (ps*ps*0.3):   
                patch_vars.append(float(gray_f[y:y+ps, x:x+ps].std()))
    pv = np.array(patch_vars) if patch_vars else np.array([0.0])
    patch_var_mean = float(pv.mean())
    patch_var_p90  = float(np.percentile(pv, 90))

    gf  = gray.astype(np.float32) - float(gray.mean())
    gf[~mask] = 0.0
    mag = np.abs(np.fft.fftshift(np.fft.fft2(gf)))
    h, w = mag.shape; cy, cx = h//2, w//2
    R = np.sqrt((np.ogrid[:h,:w][1]-cx)**2 +
                (np.ogrid[:h,:w][0]-cy)**2).astype(np.float32)
    lo_energy = float(mag[R < 20].sum())
    hi_energy = float(mag[R >= 20].sum())
    fft_hi_lo_ratio = hi_energy / (lo_energy + 1e-8)   

    return {
        'contrast':        contrast,
        'homogeneity':     homogeneity,
        'energy':          energy,
        'correlation':     correlation,
        'patch_var_mean':  patch_var_mean,
        'patch_var_p90':   patch_var_p90,
        'fft_hi_lo_ratio': fft_hi_lo_ratio,
    }


def _abs_diff_score(v1: float, v2: float, max_diff: float) -> float:
    return float(100.0 * (1.0 - np.clip(abs(v1 - v2) / max_diff, 0.0, 1.0)))


def surface_pattern_dimension(img1: "Image.Image", img2: "Image.Image"):
    f1 = _texture_diagnostic_features(img1)
    f2 = _texture_diagnostic_features(img2)
    s_homogeneity  = _abs_diff_score(f1['homogeneity'],     f2['homogeneity'],     0.50)
    s_patch_var    = _abs_diff_score(f1['patch_var_mean'],  f2['patch_var_mean'],  40.0)
    s_fft          = _abs_diff_score(f1['fft_hi_lo_ratio'], f2['fft_hi_lo_ratio'], 50.0)
    s_contrast     = _abs_diff_score(f1['contrast'],        f2['contrast'],        15.0)
    s_energy       = _abs_diff_score(f1['energy'],          f2['energy'],           0.5)

    signals  = [s_homogeneity, s_patch_var, s_fft, s_contrast, s_energy]
    weights  = [0.30,           0.25,        0.25,  0.10,        0.10]
    weighted = sum(s*w for s,w in zip(signals, weights))
    top3_min = float(np.sort(signals[:3])[0]) 
    score    = weighted * 0.60 + top3_min * 0.40

    return float(score), {
        "homogeneity_score": round(s_homogeneity, 2),
        "patch_var_score":   round(s_patch_var,   2),
        "fft_score":         round(s_fft,         2),
        "contrast_score":    round(s_contrast,    2),
        "energy_score":      round(s_energy,      2),
        "raw_homogeneity":   round(f1['homogeneity'],    3),
        "raw_patch_var":     round(f1['patch_var_mean'], 2),
        "raw_fft_ratio":     round(f1['fft_hi_lo_ratio'],2),
        "classical_score":   round(score, 2),   
        "aggregate":         round(score,  2),
    }


def _sleeve_length_score(img1: "Image.Image", img2: "Image.Image") -> float:
    """
    Estimate whether both garments have the same sleeve length by comparing
    the vertical extent of the foreground mask relative to its width.

    A long-sleeve garment has a taller foreground blob than a short-sleeve
    or sleeveless one.  We compare the aspect ratio of the bounding box of
    the foreground mask for each image.

    Returns a score in [0, 100]:
      ~100  → both have the same sleeve length
      ~0    → clearly different (e.g. long vs short sleeve)
    """
    def _fg_aspect(img):
        arr  = np.array(img.copy().resize((256, 256)))
        mask = _foreground_mask(arr).astype(np.uint8)
        rows = mask.any(axis=1)
        cols = mask.any(axis=0)
        if not rows.any() or not cols.any():
            return 1.0   # fallback: neutral
        h = rows.sum()
        w = cols.sum()
        return float(h) / float(max(w, 1))

    ar1 = _fg_aspect(img1)
    ar2 = _fg_aspect(img2)
    diff = abs(ar1 - ar2)
    # A difference of 0.35+ in aspect ratio reliably separates long/short sleeve
    score = 100.0 * (1.0 - np.clip(diff / 0.35, 0.0, 1.0))
    return float(score)


def structure_dimension(img1, img2):
    s_dino       = _safe_cos(_dino_feat(img1), _dino_feat(img2))
    s_clip       = _safe_cos(_clip_feat(img1), _clip_feat(img2))
    s_dino_patch = _safe_cos(_dino_patch_feat(img1), _dino_patch_feat(img2))
    s_dino_cov   = _safe_cos(_dino_patch_covariance(img1), _dino_patch_covariance(img2))
    s_sil        = _silhouette_dice(img1, img2)
    s_sleeve     = _sleeve_length_score(img1, img2)

    # Sleeve-length is a hard structural signal: if the aspect ratios differ
    # significantly, penalise the structure score directly.  Weight it at 0.10
    # and reduce the other weights proportionally so they still sum to 1.0.
    W_SLEEVE = 0.10
    scale    = 1.0 - W_SLEEVE   # 0.90

    score = (s_dino        * W_DINO        * scale
             + s_clip      * W_CLIP        * scale
             + s_dino_patch * W_DINO_PATCH_W * scale
             + s_dino_cov  * W_DINO_COV_W  * scale
             + s_sleeve    * W_SLEEVE)

    return float(score), {
        "dino_global":      round(s_dino,       2),
        "clip_global":      round(s_clip,       2),
        "dino_patch":       round(s_dino_patch, 2),
        "dino_covariance":  round(s_dino_cov,   2),
        "sleeve_length":    round(s_sleeve,     2),
        "silhouette_debug": round(s_sil,        2),
        "aggregate":        round(score,        2),
    }

def _loftr_score(img1, img2):
  
    t1 = loftr_transform(img1.copy()).unsqueeze(0).to(DEVICE)
    t2 = loftr_transform(img2.copy()).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        batch = {"image0": t1, "image1": t2}
        loftr_matcher(batch)

        conf_tensor = (
            batch.get("matching_scores")   
            or batch.get("confidence")   
            or batch.get("mconf")        
        )

        if conf_tensor is not None:
            conf      = conf_tensor.cpu().numpy()
            high_conf = int((conf >= LOFTR_CONF_THRESHOLD).sum())
        else:
            kpts      = batch.get("keypoints0") or batch.get("mkpts0_f")
            high_conf = int(kpts.shape[0]) if kpts is not None else 0

    del t1, t2
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    score = (high_conf - LOFTR_MATCH_SCALE_MIN) / \
            (LOFTR_MATCH_SCALE_MAX - LOFTR_MATCH_SCALE_MIN)
    return float(np.clip(score * 100.0, 0.0, 100.0)), high_conf

def _akaze_score(img1, img2):
   
    def to_grey(img):
        return cv2.cvtColor(
            np.array(img.copy().resize((640, 480))), cv2.COLOR_RGB2GRAY)
    g1, g2   = to_grey(img1), to_grey(img2)
    akaze    = cv2.AKAZE_create()
    kp1, d1  = akaze.detectAndCompute(g1, None)
    kp2, d2  = akaze.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(d1) < 4 or len(d2) < 4:
        return 0.0, 0
    bf      = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(d1, d2, k=2)
    good    = [m for m, n in matches
               if len([m, n]) == 2 and m.distance < AKAZE_RATIO_THRESH * n.distance]

    
    inliers = len(good)  
    if len(good) >= 8:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if mask is not None:
            inliers = int(mask.ravel().sum())

    score   = (inliers - LOFTR_MATCH_SCALE_MIN) / \
              (LOFTR_MATCH_SCALE_MAX - LOFTR_MATCH_SCALE_MIN)
    return float(np.clip(score * 100.0, 0.0, 100.0)), inliers

def _lbp_hist(img) -> np.ndarray:
    SIZE = 256
    arr  = np.array(img.copy().resize((SIZE, SIZE)))
    mask = _foreground_mask(arr)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.uint8)

    def _riu2_lbp(gray_img, radius, n_points):
        lbp = np.zeros_like(gray_img, dtype=np.int32)
        angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        for a in angles:
            dx = int(round(radius * np.cos(a)))
            dy = int(round(radius * np.sin(a)))
            shifted = np.roll(np.roll(gray_img, dy, axis=0), dx, axis=1)
            lbp += (shifted >= gray_img).astype(np.int32)
        return lbp.astype(np.uint8) 

    lbp_r1 = _riu2_lbp(gray, radius=1, n_points=8)
    lbp_r2 = _riu2_lbp(gray, radius=2, n_points=12)
    lbp_r3 = _riu2_lbp(gray, radius=3, n_points=16)

    fg = mask.flatten()

    def _global_hist(lbp_map, n_bins):
        h = np.bincount(lbp_map.flatten()[fg], minlength=n_bins).astype(np.float32)
        h /= h.sum() + 1e-8
        return h

    h1 = _global_hist(lbp_r1, 9)    
    h2 = _global_hist(lbp_r2, 13)   
    h3 = _global_hist(lbp_r3, 17)  

    all_lbp = lbp_r1.flatten()[fg].astype(np.float32)
    if len(all_lbp) == 0:
        all_lbp = lbp_r1.flatten().astype(np.float32)
    tex_mean = np.array([all_lbp.mean() / 8.0], dtype=np.float32)
    tex_std  = np.array([all_lbp.std()  / 4.0], dtype=np.float32)
    p10, p90 = np.percentile(all_lbp, 10), np.percentile(all_lbp, 90)
    tex_range = np.array([(p90 - p10) / 8.0], dtype=np.float32)

    descriptor = np.concatenate([
        h1 * 0.35,
        h2 * 0.35,
        h3 * 0.20,
        tex_mean * 0.035,
        tex_std  * 0.035,
        tex_range * 0.030,
    ]).astype(np.float32)
    descriptor /= descriptor.sum() + 1e-8
    return descriptor

def _ocr_score(img1, img2):
    def extract(img):
        img   = img.copy().resize((1024, 1024))
        gray  = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray  = clahe.apply(gray)
        _, ot = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        ad    = cv2.adaptiveThreshold(gray, 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
        t_o = set(re.findall(r'[A-Za-z0-9]{3,}',
                  pytesseract.image_to_string(ot, config="--psm 11").lower()))
        t_a = set(re.findall(r'[A-Za-z0-9]{3,}',
                  pytesseract.image_to_string(ad, config="--psm 11").lower()))
        return t_o if len(t_o) >= len(t_a) else t_a
    t1, t2 = extract(img1), extract(img2)
    if not t1 or not t2: return 0.0, False
    j = len(t1 & t2) / len(t1 | t2)
    s = SequenceMatcher(None, " ".join(sorted(t1)), " ".join(sorted(t2))).ratio()
    return float((j*0.6 + s*0.4)*100.0), True

def design_dimension(img1, img2):
    kp_method = "none"
    s_kp, n_matches = 0.0, 0

    if LOFTR_AVAILABLE and loftr_matcher is not None:
        s_kp, n_matches = _loftr_score(img1, img2)
        kp_method = "LoFTR"

    if n_matches < LOFTR_MATCH_SCALE_MIN:
        s_kp_akaze, n_akaze = _akaze_score(img1, img2)
        if n_akaze > n_matches:
            s_kp, n_matches = s_kp_akaze, n_akaze
            kp_method = "AKAZE_fallback" if kp_method == "LoFTR" else "AKAZE"

    _h1_lbp = _lbp_hist(img1)
    _h2_lbp = _lbp_hist(img2)
    s_lbp = float(100.0 * (1.0 - np.clip(
        cv2.compareHist(_h1_lbp.reshape(-1, 1), _h2_lbp.reshape(-1, 1),
                        cv2.HISTCMP_BHATTACHARYYA), 0.0, 1.0)))
    s_logo, logo_ok = _ocr_score(img1, img2)

    if logo_ok:
        w_kp, w_lbp, w_logo = W_LOFTR, W_LBP, W_LOGO
    else:
        extra = W_LOGO
        w_kp   = W_LOFTR + extra * 0.40
        w_lbp  = W_LBP   + extra * 0.60  
        w_logo = 0.0

    if s_kp < 10.0 and s_logo < 40.0 and logo_ok:
        w_lbp  = w_lbp + w_logo
        w_logo = 0.0

    score = s_kp * w_kp + s_lbp * w_lbp + s_logo * w_logo

    return float(score), {
        "keypoint_method":    kp_method,
        "keypoint_score":     round(s_kp,   2),
        "keypoint_n_matches": n_matches,
        "lbp_texture":        round(s_lbp,  2),
        "logo_text":          round(s_logo, 2),
        "logo_ocr_found":     logo_ok,
        "aggregate":          round(score,  2),
    }

def diagnose(img1: Image.Image, img2: Image.Image) -> None:
   
    print("\n=== DIAGNOSTIC REPORT ===")
    sat1, sat2 = _image_saturation(img1), _image_saturation(img2)
    print(f"  Image saturation:  img1={sat1:.1f}  img2={sat2:.1f}  "
          f"(threshold={SAT_THRESHOLD}) → "
          f"{'color' if sat1>SAT_THRESHOLD else 'grey'} / "
          f"{'color' if sat2>SAT_THRESHOLD else 'grey'}")

    print("\n-- COLOR SIGNALS --")
    if sat1 > SAT_THRESHOLD and sat2 > SAT_THRESHOLD:
        s_hue_hist = _sig_chroma_hue_histogram(img1, img2)
        s_dominant = _sig_dominant_chroma_color(img1, img2)
        s_peak, _, _ = _sig_hue_peak_distance(img1, img2)
        print(f"  chroma_hue_histogram : {s_hue_hist:.1f}")
        print(f"  dominant_chroma      : {s_dominant:.1f}")
        print(f"  hue_peak_distance    : {s_peak:.1f}")
    else:
        s_hist = _sig_lum_histogram(img1, img2)
        s_spatial = _sig_lum_spatial(img1, img2)
        s_ratio = _sig_lum_ratio(img1, img2)
        s_contrast = _sig_lum_contrast(img1, img2)
        print(f"  lum_histogram  : {s_hist:.1f}")
        print(f"  lum_spatial    : {s_spatial:.1f}")
        print(f"  lum_ratio      : {s_ratio:.1f}")
        print(f"  lum_contrast   : {s_contrast:.1f}")

    print("\n-- STRUCTURE SIGNALS --")
    s_dino = _safe_cos(_dino_feat(img1), _dino_feat(img2))
    s_clip = _safe_cos(_clip_feat(img1), _clip_feat(img2))
    s_sil  = _silhouette_dice(img1, img2)
    print(f"  dino       : {s_dino:.1f}")
    print(f"  clip       : {s_clip:.1f}")
    print(f"  silhouette : {s_sil:.1f}  (debug only, not in score)")

    print("\n-- DESIGN SIGNALS --")
    if LOFTR_AVAILABLE and loftr_matcher is not None:
        kp_score, n_matches = _loftr_score(img1, img2)
        print(f"  loftr  : {kp_score:.1f}  (n_matches={n_matches})")
    else:
        kp_score, n_matches = _akaze_score(img1, img2)
        print(f"  akaze  : {kp_score:.1f}  (n_matches={n_matches})")
    _d1_lbp = _lbp_hist(img1)
    _d2_lbp = _lbp_hist(img2)
    s_lbp = float(100.0 * (1.0 - np.clip(
        cv2.compareHist(_d1_lbp.reshape(-1, 1), _d2_lbp.reshape(-1, 1),
                        cv2.HISTCMP_BHATTACHARYYA), 0.0, 1.0)))
    print(f"  lbp    : {s_lbp:.1f}")

    print("\n-- FINAL --")
    result = full_similarity(img1, img2)
    print(f"  color     : {result['dimension_scores']['color']:.1f}")
    print(f"  structure : {result['dimension_scores']['structure']:.1f}")
    print(f"  design    : {result['dimension_scores']['design']:.1f}")
    print(f"  gate_fired: {result['gate_fired']}  gate_value={result['gate_value']:.1f}")
    print(f"  FINAL SCORE: {result['score']}  matched={result['matched']}")
    print("=========================\n")

def full_similarity(img1: Image.Image, img2: Image.Image) -> dict:
    img1, img2 = img1.copy(), img2.copy()
    img1_clean = _remove_background(img1)
    img2_clean = _remove_background(img2)
    img1_norm = _platform_normalise(img1_clean)
    img2_norm = _platform_normalise(img2_clean)

    cat_ok, cat_idx1, cat_idx2, cat1, cat2 = validate_category(img1_clean, img2_clean)
    if not cat_ok:
        print(f"  [validate_category] REJECTED: '{cat1}' vs '{cat2}'")
        return {
            "score": 0.0, "matched": False, "threshold": MATCH_THRESHOLD,
            # "rejection_reason": f"category_mismatch: '{cat1}' vs '{cat2}'",
            "dimension_scores": {"color": 0.0, "structure": 0.0,
                                  "design": 0.0, "pattern": 0.0},
            "model_version": MODEL_VERSION,
        }

    brand_ok, b_idx1, b_idx2, brand1, brand2 = validate_brand(img1_clean, img2_clean)
    if not brand_ok:
        print(f"  [validate_brand] REJECTED: '{brand1}' vs '{brand2}'")
        return {
            "score": 0.0, "matched": False, "threshold": MATCH_THRESHOLD,
            # "rejection_reason": f"brand_mismatch: '{brand1}' vs '{brand2}'",
            "dimension_scores": {"color": 0.0, "structure": 0.0,
                                  "design": 0.0, "pattern": 0.0},
            "model_version": MODEL_VERSION,
        }
    col_score, col_detail, gate_val, gate_thr, gate_cap = color_dimension(
        img1_norm, img2_norm)
    str_score, str_detail = structure_dimension(img1_clean, img2_clean)
    des_score, des_detail = design_dimension(img1_clean, img2_clean)
    pat_score, pat_detail = surface_pattern_dimension(img1_clean, img2_clean)

    gate_fired   = gate_val < gate_thr
    sil_score    = str_detail.get("silhouette_debug", 100.0)
    dino_score   = str_detail.get("dino_global", str_detail.get("dino", 100.0))
    is_grey_path = col_detail.get("path") == "B_luminance"
    if str_score < STRUCTURE_GATE:
        return {
            "score": round(str_score, 2), "matched": False,
            "threshold": MATCH_THRESHOLD,
            "dimension_scores": {
                "color":     round(col_score, 2), "structure": round(str_score, 2),
                "design":    round(des_score, 2), "pattern":   round(pat_score, 2),
            },
            "model_version": MODEL_VERSION,
        }
    if col_score < COLOR_VARIANT_GATE:
        return {
            "score": round(col_score, 2), "matched": False,
            "threshold": MATCH_THRESHOLD,
            "dimension_scores": {
                "color":     round(col_score, 2), "structure": round(str_score, 2),
                "design":    round(des_score, 2), "pattern":   round(pat_score, 2),
            },
            "model_version": MODEL_VERSION,
        }
    arith_score = (col_score * Wc_ + str_score * Ws_ +
                   des_score * Wd_ + pat_score * Wp_)
    raw_score   = _weighted_geomean(
        [col_score, str_score, des_score, pat_score],
        [Wc_,       Ws_,       Wd_,       Wp_]
    )
    color_str_min = min(col_score, str_score)
    if str_score >= 85.0 and col_score >= 65.0:
        blend_alpha = 1.0
    elif color_str_min >= 70.0:
        blend_alpha = 0.90
    elif color_str_min >= 62.0:
        blend_alpha = min(0.85, (color_str_min - 62.0) / 8.0 * 0.15 + 0.70)
    else:
        design_penalty = max(0.0, (60.0 - des_score) / 60.0)
        blend_alpha    = min(0.50, design_penalty * 0.50)

    final_score = raw_score * (1.0 - blend_alpha) + arith_score * blend_alpha

    if gate_fired:
        final_score = min(final_score, gate_cap)

    classical_pat = pat_detail.get("classical_score", pat_score)
    three_signal_agree = (col_score >= 65.0 and str_score >= 83.0
                          and classical_pat >= 62.0
                          and des_score >= 45.0)

    kp_score_val = des_detail.get("keypoint_score", 0.0)
    n_kp         = des_detail.get("keypoint_n_matches", 0)
    lbp_score    = des_detail.get("lbp_texture", 100.0)
    kp_confirms  = kp_score_val >= 15.0 or n_kp >= LOFTR_MATCH_SCALE_MIN
    structure_confident = (str_score >= 83.0 and color_str_min >= 65.0
                           and col_score >= 65.0 and pat_score >= 65.0
                           and des_score >= 40.0)

    kp_failed = kp_score_val < 20.0 or n_kp < LOFTR_MATCH_SCALE_MIN

    kp_near_zero = kp_score_val < 10.0 and n_kp < 10
    if kp_near_zero and str_score > 85.0 and pat_score < 80.0 and lbp_score < 55.0:
        final_score = min(final_score, MATCH_THRESHOLD - 5.0)

    if lbp_score < 50.0 and kp_failed and not three_signal_agree:
        final_score = min(final_score, MATCH_THRESHOLD - 5.0)
    elif lbp_score < 40.0 and kp_failed and not structure_confident:
        final_score = min(final_score, MATCH_THRESHOLD - 5.0)
    elif des_score < 30.0 and kp_failed and not structure_confident:
        final_score = min(final_score, MATCH_THRESHOLD - 3.0)

    if is_grey_path:
        sil_gate_fired = (sil_score < 20) and (dino_score < 76.0) and not structure_confident
    else:
        sil_gate_fired = (sil_score < 12) and (dino_score < 76.0) and not structure_confident
    if sil_gate_fired:
        final_score = min(final_score, MATCH_THRESHOLD - 10.0)

    return {
        "score":     round(final_score, 2),
        "matched":   final_score >= MATCH_THRESHOLD,
        "threshold": MATCH_THRESHOLD,
        # "category":  {"img1": cat1, "img2": cat2},
        # "brand":     {"img1": brand1, "img2": brand2},
        "dimension_scores": {
            "color":     round(col_score, 2),
            "structure": round(str_score, 2),
            "design":    round(des_score, 2),
            # "pattern":   round(pat_score, 2),
        },
        # "model_version": MODEL_VERSION,
        # "bg_removal":    "rembg" if REMBG_AVAILABLE else "heuristic",
    }

def compare_venum_products(url1: str, url2: str) -> dict:
    def download(url: str) -> str:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (compatible; VenumBot/1.0)"
            )
        }
        r = requests.get(url, timeout=30, headers=headers)
        r.raise_for_status()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        tmp.write(r.content)
        tmp.close()
        return tmp.name

    p1 = download(url1)
    p2 = download(url2)
    try:
        img1 = Image.open(p1).convert("RGB")
        img2 = Image.open(p2).convert("RGB")
        return full_similarity(img1, img2)
    finally:
        for p in (p1, p2):
            try:
                os.remove(p)
            except OSError:
                pass


def compare_images_from_files(path1: str, path2: str) -> dict:
    img1 = Image.open(path1).convert("RGB")
    img2 = Image.open(path2).convert("RGB")
    return full_similarity(img1, img2)


def compare_pil_images(img1: Image.Image, img2: Image.Image) -> dict:
    return full_similarity(img1.convert("RGB"), img2.convert("RGB"))

if __name__ == "__main__":
    import sys

    def _is_url(s):
        return s.startswith("http://") or s.startswith("https://")

    if len(sys.argv) == 3:
        a1, a2 = sys.argv[1], sys.argv[2]
    else:
        a1 = input("URL 1: ").strip()
        a2 = input("URL 2: ").strip()

    if _is_url(a1) and _is_url(a2):
        result = compare_venum_products(a1, a2)
    elif not _is_url(a1) and not _is_url(a2):
        result = compare_images_from_files(a1, a2)
    else:
        def _load(src):
            if _is_url(src):
                r = requests.get(src, timeout=30)
                r.raise_for_status()
                import io
                return Image.open(io.BytesIO(r.content)).convert("RGB")
            return Image.open(src).convert("RGB")
        result = compare_pil_images(_load(a1), _load(a2))

    print(json.dumps(result, indent=2))