import os
import numpy as np

# paths

REPO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_LM_DIR = os.path.join(REPO_DIR, "data_lm")
DATA_TRAIN_DIR = os.path.join(REPO_DIR, "data_train")
DATA_TEST_DIR = os.path.join(REPO_DIR, "data_test")
MODEL_DIR = os.path.join(REPO_DIR, "models")
RESULT_DIR = os.path.join(REPO_DIR, "results")
SCORE_DIR = os.path.join(REPO_DIR, "scores")

# GPT encoding model parameters

TRIM = 5
STIM_DELAYS = [1, 2, 3, 4]
RESP_DELAYS = [-4, -3, -2, -1]
ALPHAS = np.logspace(1, 3, 10)
NBOOTS = 50
VOXELS = 10000
CHUNKLEN = 40
GPT_LAYER = 9
GPT_WORDS = 5

# decoder parameters

RANKED = True
WIDTH = 200
NM_ALPHA = 2/3
LM_TIME = 8
LM_MASS = 0.9
LM_RATIO = 0.1
EXTENSIONS = 5

# evaluation parameters

WINDOW = 20

# devices
# CUDA is the default request. If CUDA is unavailable, fall back to Apple MPS, then CPU.
# Override with SEMANTIC_DEVICE=cuda|mps|cpu or the --device flag on the entry-point scripts.

def resolve_device(requested = None):
    """Return a torch device string, preferring CUDA and falling back to MPS or CPU."""
    import torch

    if requested is None:
        requested = os.environ.get("SEMANTIC_DEVICE", "cuda")
    requested = str(requested).strip().lower()
    if requested not in ("cuda", "mps", "cpu", "auto"):
        raise ValueError("device must be one of: cuda, mps, cpu, auto")

    cuda_ok = torch.cuda.is_available()
    mps_backend = getattr(torch.backends, "mps", None)
    mps_ok = bool(mps_backend is not None and mps_backend.is_available())

    if requested == "cpu":
        return "cpu"
    if requested == "mps":
        if mps_ok:
            return "mps"
        return "cpu"
    if requested == "cuda":
        if cuda_ok:
            return "cuda"
        if mps_ok:
            return "mps"
        return "cpu"

    # auto
    if cuda_ok:
        return "cuda"
    if mps_ok:
        return "mps"
    return "cpu"

def configure_device(requested = None):
    """Set GPT, encoding-model, and stimulus-model devices from one request."""
    global DEVICE, GPT_DEVICE, EM_DEVICE, SM_DEVICE
    DEVICE = resolve_device(requested)
    GPT_DEVICE = DEVICE
    EM_DEVICE = DEVICE
    SM_DEVICE = DEVICE
    return DEVICE

DEVICE = None
GPT_DEVICE = "cuda"
EM_DEVICE = "cuda"
SM_DEVICE = "cuda"
configure_device()
