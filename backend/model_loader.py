import os
from dataclasses import dataclass
from typing import Optional, List

import torch

from torch_models import BinaryCnnLstm, AccidentTypesCnnLstm


BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "model")

@dataclass(frozen=True)
class LoadedModel:
    model: torch.nn.Module
    class_names: List[str]


def _resolve_model_path(mode: str) -> Optional[str]:
    """
    Resolve the appropriate model file path based on the requested mode.

    Expected filenames inside `backend/model/` (PyTorch):
    - Binary (2-class) detector:  `best_binary_model.pth`
    - 8-class accident types:     `best_accident_types_model.pth`
    """
    if mode == "binary":
        candidates = ["best_binary_model.pth"]
    else:
        # "multi" (8-class) or any other value defaults to the multi-class model.
        candidates = ["best_accident_types_model.pth"]

    for filename in candidates:
        model_path = os.path.join(MODEL_DIR, filename)
        if os.path.exists(model_path):
            return model_path

    return None


def load_model(mode: str = "multi") -> Optional[LoadedModel]:
    """
    Try to load the trained traffic accident classification model.

    Returns the loaded model instance if the model file exists, otherwise None.

    How to integrate the real models:
    1. Copy your trained model files into `backend/model/`:
       - Binary model (Normal vs Accident):   `best_binary_model.pth`
       - 8-class model:                       `best_accident_types_model.pth`
    2. In `predict_video`, replace the mock/random prediction logic with:
           prediction = model.predict(frames)  # frames: preprocessed input batch
    3. Obtain the predicted class index using:
           import numpy as np
           class_index = int(np.argmax(prediction, axis=1)[0])
    4. Map `class_index` to a class name from the corresponding classes list.
    """
    model_path = _resolve_model_path(mode)
    if model_path is None:
        return None

    ckpt = torch.load(model_path, map_location="cpu")

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        class_names = ckpt.get("class_names")

        if mode == "binary":
            num_classes = int(ckpt.get("num_classes", 2))
            model = BinaryCnnLstm(num_classes=num_classes, hidden_size=128)
        else:
            num_classes = int(ckpt.get("num_classes", 8))
            model = AccidentTypesCnnLstm(num_classes=num_classes, hidden_size=64, dropout=0.3)

        model.load_state_dict(state_dict, strict=True)
        model.eval()

        if not isinstance(class_names, list) or not class_names:
            # Fall back to generic labels if checkpoint doesn't include them
            class_names = [str(i) for i in range(num_classes)]

        return LoadedModel(model=model, class_names=class_names)

    # TorchScript or fully-saved model support (optional)
    try:
        model = torch.jit.load(model_path, map_location="cpu")
        model.eval()
        return LoadedModel(model=model, class_names=[])
    except Exception:
        return None


