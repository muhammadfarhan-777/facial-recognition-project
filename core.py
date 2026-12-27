"""Shared code: network, face detection/alignment, preprocessing and model loading."""
import hashlib
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
YUNET = ROOT / "vision" / "models" / "face_detection_yunet_2023mar.onnx"
MODEL_PATH = ROOT / "artifacts" / "face_model.pt"
SIZE, EMBED_DIM = 112, 128
# Where eyes, nose and mouth corners should land in a 112x112 crop (alignment).
TEMPLATE = np.float32([[38.3, 51.7], [73.5, 51.5], [56.0, 71.7], [41.5, 92.4], [70.7, 92.2]])


class Block(nn.Module):
    """Residual block: two 3x3 convolutions plus a skip connection."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.PReLU(cout),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class FaceNet(nn.Module):
    """Our own small residual embedding network, trained from scratch."""

    def __init__(self, dim=EMBED_DIM):
        super().__init__()
        layers = [nn.Conv2d(3, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.PReLU(32)]
        cin = 32
        for cout in (32, 64, 128, 256):
            layers += [Block(cin, cout, 2), Block(cout, cout, 1)]
            cin = cout
        self.features = nn.Sequential(*layers)  # output: 256 x 7 x 7
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(256 * 7 * 7, dim, bias=False), nn.BatchNorm1d(dim))

    def forward(self, x):
        return F.normalize(self.head(self.features(x)), dim=1)


class Detector:
    """OpenCV YuNet. Used only to find, align and crop faces."""

    def __init__(self):
        self.net = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.7, 0.3, 500)
        self.lock = threading.Lock()

    def detect(self, image):
        """Return YuNet rows (x, y, w, h, 5 landmarks, score) in image pixels."""
        for side in (640, 320):  # second pass catches very large close-up faces
            scale = min(1.0, side / max(image.shape[:2]))
            small = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
            with self.lock:
                self.net.setInputSize((small.shape[1], small.shape[0]))
                _, faces = self.net.detect(small)
            if faces is not None:
                faces[:, :14] /= scale
                return faces
        return np.empty((0, 15), np.float32)


def align(image, face):
    """Rotate and scale the face so its landmarks match TEMPLATE."""
    points = np.float32(face[4:14]).reshape(5, 2)
    matrix, _ = cv2.estimateAffinePartial2D(points, TEMPLATE, method=cv2.LMEDS)
    if matrix is None:
        x, y, w, h = face[:4].astype(int)
        return cv2.resize(image[max(y, 0):y + h, max(x, 0):x + w], (SIZE, SIZE))
    return cv2.warpAffine(image, matrix, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)


def to_tensor(crops):
    """List of BGR uint8 crops -> normalised RGB batch in [-1, 1]."""
    batch = np.stack(crops)[..., ::-1].copy()
    return torch.from_numpy(batch).permute(0, 3, 1, 2).float().div(127.5).sub(1)


@torch.no_grad()
def embed(model, crops, batch=64):
    """Embed crops, averaging each with its mirror image."""
    device = next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(crops), batch):
        x = to_tensor(crops[i:i + batch]).to(device)
        out.append(F.normalize(model(x) + model(x.flip(3)), dim=1).cpu())
    return torch.cat(out).numpy()


def load_model(path=MODEL_PATH):
    """Return (model, saved bundle, short id of the weights file)."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"No model at {path}. Train first: python train.py --compare")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    model = FaceNet(bundle["config"]["embed_dim"])
    model.load_state_dict(bundle["state_dict"])
    return model.eval(), bundle, hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]
