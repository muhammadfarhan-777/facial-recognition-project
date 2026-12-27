import logging
import pickle
from collections.abc import Mapping
from pathlib import Path

import torch

from models.embedding_model import FaceEmbeddingNet


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "weights"
    / "best_model_semi_hard_margin_0.3_30_epochs.pth"
)
EMBEDDING_SIZE = 128
logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when the configured embedding checkpoint cannot be loaded."""


class ModelUnavailableError(RuntimeError):
    """Raised when inference is requested before a model is available."""


class EmbeddingModelService:
    def __init__(self, checkpoint_path: str | Path = DEFAULT_CHECKPOINT):
        path = Path(checkpoint_path)
        self.checkpoint_path = path if path.is_absolute() else PROJECT_ROOT / path
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model: FaceEmbeddingNet | None = None
        self.load_error: str | None = None
        self._load_attempted = False

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> bool:
        """Load the checkpoint at most once; return whether loading succeeded."""
        if self._load_attempted:
            return self.is_loaded
        self._load_attempted = True

        if not self.checkpoint_path.is_file():
            self.load_error = (
                f"Checkpoint file not found: '{self.checkpoint_path}'."
            )
            raise ModelLoadError(self.load_error)

        try:
            state_dict = torch.load(
                self.checkpoint_path,
                map_location=self.device,
                weights_only=True,
            )
            if not isinstance(state_dict, Mapping):
                raise TypeError("Checkpoint must contain a model state dictionary.")

            model = FaceEmbeddingNet(embedding_size=EMBEDDING_SIZE)
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()
        except (
            EOFError,
            OSError,
            pickle.UnpicklingError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            self.load_error = (
                f"Could not load checkpoint '{self.checkpoint_path}': {error}"
            )
            raise ModelLoadError(self.load_error) from error

        self.model = model
        self.load_error = None
        logger.info(
            "Loaded embedding checkpoint %s on %s.",
            self.checkpoint_path,
            self.device,
        )
        return True

    def embed(self, image_tensor: torch.Tensor) -> list[float]:
        if self.model is None:
            reason = self.load_error or "The embedding model is not loaded."
            raise ModelUnavailableError(reason)

        with torch.inference_mode():
            embedding = self.model(
                image_tensor.unsqueeze(0).to(self.device)
            )
        return embedding[0].cpu().tolist()
