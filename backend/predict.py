from typing import Tuple

import cv2
import numpy as np

from model_loader import load_model
import torch


MULTI_CLASS_LABELS = [
    "Normal Traffic",
    "Rear-end Collision",
    "Front-end Collision",
    "Side Collision",
    "Side Rollover",
    "Rear-end Rollover",
    "Front-end Rollover",
    "General Accident",
]


def _extract_and_preprocess_frames(video_path: str, max_frames: int = 16) -> np.ndarray:
    """
    Extract up to `max_frames` frames from the video, resize to 224x224,
    normalize pixel values to [0, 1], and return as a NumPy array suitable
    for feeding into a CNN+LSTM style model.

    Output shape: (1, num_frames, 224, 224, 3)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open video file with OpenCV.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []

    # Sample frames across the whole clip (more robust than "first 16 frames").
    if total_frames > 0:
        indices = np.linspace(0, max(total_frames - 1, 0), num=max_frames, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
    else:
        # Fallback: sequential read if frame count is unavailable
        for _ in range(max_frames):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)

    cap.release()

    if not frames:
        raise RuntimeError("No frames could be read from the uploaded video.")

    # Pad/truncate to exactly `max_frames`
    if len(frames) < max_frames:
        frames.extend([frames[-1]] * (max_frames - len(frames)))
    frames = frames[:max_frames]

    processed = []
    for frame in frames:
        # OpenCV reads BGR; ResNet training typically uses RGB.
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (224, 224))
        frame_f = frame_resized.astype("float32") / 255.0

        # ImageNet normalization (common for ResNet backbones)
        mean = np.array([0.485, 0.456, 0.406], dtype="float32")
        std = np.array([0.229, 0.224, 0.225], dtype="float32")
        frame_norm = (frame_f - mean) / std
        processed.append(frame_norm)

    frame_array = np.stack(processed, axis=0)  # (T, 224, 224, 3)
    frame_array = np.expand_dims(frame_array, axis=0)  # (1, T, 224, 224, 3)

    return frame_array


def predict_video(video_path: str, mode: str = "multi") -> Tuple[str, float, list]:
    """
    Main prediction function used by the FastAPI endpoint.

    Steps:
    1. Extract and preprocess frames from the input video.
    2. Attempt to load a trained model via `load_model(mode=mode)`.
    3. If a model exists, this is where real inference would run.
       For now, we always fall back to mock predictions unless
       you integrate the real model (see comments below).
    4. Return `(predicted_class_name, confidence_score)`.
    """
    frames = _extract_and_preprocess_frames(video_path)

    # Try to load the trained model (may return None if the file does not exist).
    model = load_model(mode=mode)

    if model is None:
        raise RuntimeError(
            f"No model could be loaded for mode='{mode}'. "
            f"Make sure the correct .pth file exists in backend/model/ "
            f"and is a TorchScript or fully-saved PyTorch model (not only a state_dict)."
        )

    # Real inference (PyTorch). We try a couple of common tensor layouts:
    # - (N, T, C, H, W)
    # - (N, C, T, H, W)
    #
    # Your model should output either:
    # - Binary: (N, 1) sigmoid/logit OR (N, 2) logits/probs
    # - Multi:  (N, 8) logits/probs
    try:
        with torch.inference_mode():
            x = torch.from_numpy(frames).float()  # (1, T, H, W, C)
            x = x.permute(0, 1, 4, 2, 3).contiguous()  # (1, T, C, H, W)

            # Our reconstructed models expect (N, T, C, H, W).
            y = model.model(x)

            if isinstance(y, (tuple, list)):
                y = y[0]

            y_np = y.detach().cpu().numpy()

            labels = model.class_names or (MULTI_CLASS_LABELS if mode != "binary" else [])

            def _as_probabilities(vec: np.ndarray) -> np.ndarray:
                """
                Convert model output vector to probabilities.
                If it already looks like probabilities (sums ~ 1, within [0,1]),
                return as-is; otherwise apply softmax (treat as logits).
                """
                v = vec.astype("float64")
                if v.ndim != 1:
                    v = v.reshape(-1)
                s = float(np.sum(v))
                if np.all(v >= 0.0) and np.all(v <= 1.0) and abs(s - 1.0) < 1e-3:
                    return v
                exp = np.exp(v - np.max(v))
                return exp / float(np.sum(exp))

            # Handle binary output variants
            if mode == "binary":
                if y_np.ndim == 2 and y_np.shape[1] == 2:
                    probs = _as_probabilities(y_np[0])
                    class_index = int(np.argmax(probs))
                    predicted_class = (
                        labels[class_index] if labels and class_index < len(labels) else str(class_index)
                    )
                    top_idx = np.argsort(-probs)[:2].tolist()
                    top_k = [
                        {"class": labels[i] if labels and i < len(labels) else str(i), "p": float(probs[i])}
                        for i in top_idx
                    ]
                    return predicted_class, float(probs[class_index]), top_k

                raise RuntimeError(f"Unexpected binary model output shape: {y_np.shape}. Expected (1,2).")

            # Multi-class (8-class)
            if y_np.ndim == 2 and y_np.shape[1] == 8:
                probs = _as_probabilities(y_np[0])
                class_index = int(np.argmax(probs))
                predicted_class = (
                    labels[class_index] if labels and class_index < len(labels) else MULTI_CLASS_LABELS[class_index]
                )
                confidence = float(probs[class_index])
                top_idx = np.argsort(-probs)[:3].tolist()
                top_k = [
                    {
                        "class": labels[i] if labels and i < len(labels) else MULTI_CLASS_LABELS[i],
                        "p": float(probs[i]),
                    }
                    for i in top_idx
                ]
                return predicted_class, confidence, top_k

            raise RuntimeError(
                f"Unexpected 8-class model output shape: {y_np.shape}. "
                f"Expected (1,{len(MULTI_CLASS_LABELS)})."
            )
    except Exception as exc:
        raise RuntimeError(f"Model inference failed: {exc}") from exc

