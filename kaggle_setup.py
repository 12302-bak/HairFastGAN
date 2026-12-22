"""Prepare HairFastGAN in a Kaggle notebook (or any fresh Linux GPU machine).

Usage (from the repository root):
    python kaggle_setup.py
    python kaggle_setup.py --inference-only   # skip ~1.2GB of training-only weights
    python kaggle_setup.py --skip-install --skip-download --skip-warmup

The script only pip-installs modules that are not importable yet, so it will not
downgrade/upgrade the CUDA PyTorch/NumPy already provided by Kaggle.
"""
import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ID = "AIRI-Institute/HairFastGAN"

# (import name, ordered list of pip specs to try, required_for_inference)
PACKAGES = [
    ("addict", ["addict>=2.4.0"], True),
    ("gdown", ["gdown>=4.7"], True),
    ("dill", ["dill>=0.3.6"], True),
    ("ftfy", ["ftfy"], True),
    ("regex", ["regex"], True),
    ("clip", ["git+https://github.com/openai/CLIP.git"], True),
    ("yaml", ["PyYAML>=6.0"], True),
    ("skimage", ["scikit-image>=0.22"], True),
    ("sklearn", ["scikit-learn>=1.2"], True),
    ("joblib", ["joblib>=1.2"], True),
    ("tqdm", ["tqdm>=4.66"], True),
    ("huggingface_hub", ["huggingface_hub>=0.20"], True),
    ("cv2", ["opencv-python>=4.7"], True),
    ("pandas", ["pandas>=2.0"], False),
    ("wandb", ["wandb>=0.15"], False),
    ("torchmetrics", ["torchmetrics>=0.11"], False),
    ("torch_fidelity", ["torch-fidelity>=0.3.0"], False),
    ("dlib", ["dlib-bin>=20.0.0", "dlib>=19.24.1"], False),
    ("face_alignment", ["face-alignment>=1.3.4"], False),
]

INFERENCE_PATTERNS = [
    "input/**",
    "pretrained_models/StyleGAN/ffhq.pt",
    "pretrained_models/StyleGAN/ffhq_PCA.npz",
    "pretrained_models/encoder4editing/e4e_ffhq_encode.pt",
    "pretrained_models/FeatureStyleEncoder/143_enc.pth",
    "pretrained_models/FeatureStyleEncoder/psp_ffhq_encode.pt",
    "pretrained_models/FeatureStyleEncoder/backbone.pth",
    "pretrained_models/FeatureStyleEncoder/79999_iter.pth",
    "pretrained_models/ArcFace/backbone_ir50.pth",
    "pretrained_models/BiSeNet/face_parsing_79999_iter.pth",
    "pretrained_models/ShapeAdaptor/mask_generator.pth",
    "pretrained_models/ShapeAdaptor/shape_predictor_68_face_landmarks.dat",
    "pretrained_models/Rotate/rotate_best.pth",
    "pretrained_models/Blending/checkpoint.pth",
    "pretrained_models/PostProcess/pp_model.pth",
    "pretrained_models/PostProcess/latent_avg.pt",
    "pretrained_models/sean_checkpoints/CelebA-HQ_pretrained/latest_net_G.pth",
]

REQUIRED_INFERENCE_FILES = [
    "pretrained_models/StyleGAN/ffhq.pt",
    "pretrained_models/StyleGAN/ffhq_PCA.npz",
    "pretrained_models/encoder4editing/e4e_ffhq_encode.pt",
    "pretrained_models/FeatureStyleEncoder/143_enc.pth",
    "pretrained_models/FeatureStyleEncoder/psp_ffhq_encode.pt",
    "pretrained_models/FeatureStyleEncoder/backbone.pth",
    "pretrained_models/FeatureStyleEncoder/79999_iter.pth",
    "pretrained_models/ArcFace/backbone_ir50.pth",
    "pretrained_models/BiSeNet/face_parsing_79999_iter.pth",
    "pretrained_models/ShapeAdaptor/mask_generator.pth",
    "pretrained_models/ShapeAdaptor/shape_predictor_68_face_landmarks.dat",
    "pretrained_models/Rotate/rotate_best.pth",
    "pretrained_models/Blending/checkpoint.pth",
    "pretrained_models/PostProcess/pp_model.pth",
    "pretrained_models/PostProcess/latent_avg.pt",
    "pretrained_models/sean_checkpoints/CelebA-HQ_pretrained/latest_net_G.pth",
]

REQUIRED_TRAINING_FILES = [
    "pretrained_models/StyleGAN/ffhq.pkl",
    "pretrained_models/ArcFace/backbone_r100.pth",
    "pretrained_models/ArcFace/ir_se50.pth",
    "pretrained_models/BiSeNet/seg.pth",
    "pretrained_models/STAR/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl",
]


def _has_module(name):
    return importlib.util.find_spec(name) is not None


def install_missing():
    for module, specs, required in PACKAGES:
        if _has_module(module):
            continue
        installed = False
        for spec in specs:
            print(f"[setup] installing {spec} (missing import: {module})")
            cmd = [sys.executable, "-m", "pip", "install", "-q", spec]
            if module == "dlib":
                # avoid a long source build when no prebuilt wheel exists for this Python/OS
                cmd.append("--only-binary=:all:")
            result = subprocess.run(cmd)
            importlib.invalidate_caches()
            if result.returncode == 0 and _has_module(module):
                installed = True
                break
        if not installed:
            if required:
                raise RuntimeError(f"Could not install a package providing '{module}'")
            print(f"[setup] WARNING: optional package '{module}' not installed "
                  f"(needed only for --align / training / video / FID utilities)")


def download_assets(inference_only):
    from huggingface_hub import snapshot_download
    allow_patterns = INFERENCE_PATTERNS if inference_only else ["pretrained_models/**", "input/**"]
    print(f"[setup] downloading HairFastGAN weights from https://huggingface.co/{REPO_ID}")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="model",
        local_dir=str(ROOT),
        allow_patterns=allow_patterns,
    )


def verify_assets(inference_only):
    required = REQUIRED_INFERENCE_FILES + ([] if inference_only else REQUIRED_TRAINING_FILES)
    missing = [rel for rel in required if not (ROOT / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing pretrained assets:\n  " + "\n  ".join(missing) +
            "\nRe-run `python kaggle_setup.py` (or download them from the Hugging Face repo)."
        )
    print(f"[setup] all required weights present ({len(required)} files)")

CLIP_MODELS = {
    # Blending checkpoint uses ViT-B/16; FID/ClipModel use ViT-B/32.
    "ViT-B/16": {
        "filename": "ViT-B-16.pt",
        "sha256": "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
        "urls": [
            "https://openaipublic.azureedge.net/clip/models/"
            "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt",
            "https://huggingface.co/jinaai/clip-models/resolve/main/ViT-B-16.pt",
            "https://huggingface.co/gpt-omni/mini-omni2/resolve/main/ViT-B-16.pt",
        ],
    },
    "ViT-B/32": {
        "filename": "ViT-B-32.pt",
        "sha256": "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
        "urls": [
            "https://openaipublic.azureedge.net/clip/models/"
            "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
            "https://huggingface.co/jinaai/clip-models/resolve/main/ViT-B-32.pt",
            "https://huggingface.co/gpt-omni/mini-omni2/resolve/main/ViT-B-32.pt",
        ],
    },
}

def _sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_verified(url, dest, sha256):
    """Stream a file with requests (more robust than urllib on some notebook networks)."""
    import hashlib
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=60) as res:
        res.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in res.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    digest.update(chunk)
    if sha256 is not None and digest.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch while downloading {url}")
    tmp.replace(dest)


def warmup_downloads():
    """Pre-cache CLIP and BiSeNet's ResNet18 weights so inference works offline afterwards."""
    import torch
    try:
        import clip
        cache_root = Path.home() / ".cache" / "clip"
        for model_name, info in CLIP_MODELS.items():
            cache_file = cache_root / info["filename"]
            try:
                clip.load(model_name, device="cpu")
            except Exception:
                if not (cache_file.is_file() and
                        _sha256_file(cache_file) == info["sha256"]):
                    print(f"[setup] {model_name} download failed; retrying with requests...")
                    last_error = None
                    for url in info["urls"]:
                        try:
                            _download_verified(url, cache_file, info["sha256"])
                            last_error = None
                            break
                        except Exception as err:
                            last_error = err
                    if last_error is not None:
                        raise last_error
                clip.load(model_name, device="cpu")
            print(f"[setup] CLIP {model_name} weights ready")
    except Exception as e:
        print(f"[setup] WARNING: could not pre-cache CLIP weights: {e}")
    resnet_url = "https://download.pytorch.org/models/resnet18-5c106cde.pth"
    resnet_cache = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-5c106cde.pth"
    try:
        try:
            torch.hub.load_state_dict_from_url(resnet_url, map_location="cpu")
        except Exception:
            if not resnet_cache.is_file():
                print("[setup] ResNet18 download failed; retrying with requests...")
                _download_verified(resnet_url, resnet_cache, None)
        print("[setup] BiSeNet ResNet18 weights ready")
    except Exception as e:
        print(f"[setup] WARNING: could not pre-cache ResNet18 weights: {e}")


def main():
    parser = argparse.ArgumentParser(description="Prepare HairFastGAN for Kaggle")
    parser.add_argument("--inference-only", action="store_true",
                        help="download only inference weights (skip training-only checkpoints)")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-warmup", action="store_true")
    args = parser.parse_args()

    try:
        import torch
        print(f"[setup] torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"[setup] GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        raise SystemExit("PyTorch is not installed. On Kaggle select a GPU runtime first.")

    if not args.skip_install:
        install_missing()
    if not args.skip_download:
        download_assets(args.inference_only)
    verify_assets(args.inference_only)
    if not args.skip_warmup:
        warmup_downloads()
    print("[setup] Done. Example inference:")
    print("  python main.py --face_path=6.png --shape_path=7.png --color_path=8.png "
          "--input_dir=input --result_path=output/result.png")


if __name__ == "__main__":
    main()
