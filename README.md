# AI Traffic Accident Classification System

AI-powered system to classify short traffic videos into accident-related classes, with a full **FastAPI backend** and **Next.js (App Router) dashboard frontend**.

The system supports two modes:
- **Binary detection**: Accident vs Normal Traffic.
- **8-class detection**: Detailed accident type classification.

Even if the models change, the frontend API contract stays the same.

---

## 1. Project Structure

```text
traffic-ai-system/
  backend/
    main.py
    predict.py
    model_loader.py
    torch_models.py
    requirements.txt
    model/
      best_binary_model.pth
      best_accident_types_model.pth

  frontend/
    traffic-dashboard/
      app/
      package.json
      ...

  demo_videos/
    (optional sample videos)
```

---

## 2. Backend (FastAPI + PyTorch)

### 2.1. Features

- **Endpoint**: `POST /predict`
- **Input**:
  - `file`: uploaded video (MP4/AVI/MOV/MKV)
  - `mode`: `"binary"` or `"multi"` (form field, defaults to `"multi"`)
- **Processing pipeline**:
  1. Save uploaded video to a temporary file.
  2. Open with OpenCV.
  3. Sample **16 frames across the entire video**.
  4. Convert **BGR → RGB**, resize to **224×224**.
  5. Normalize with ImageNet mean/std (Suited for ResNet backbones).
  6. Stack frames into shape `(1, T, 224, 224, 3)`.
  7. Convert to PyTorch tensor `(1, T, C, H, W)`.
  8. Run through a **CNN+LSTM** model.
  9. Convert model outputs to probabilities and pick top class.
- **Output JSON**:

```json
{
  "prediction": "Rear-end Collision",
  "confidence": 0.87,
  "top_k": [
    {"class": "Rear-end Collision", "p": 0.87},
    {"class": "Side Collision", "p": 0.08},
    {"class": "Normal Traffic", "p": 0.03}
  ]
}
```

The frontend only uses `prediction` and `confidence`, but `top_k` is helpful for debugging or extending the UI.

### 2.2. Traffic Classes

The 8-class model uses exactly these labels:

```python
[
  "Normal Traffic",
  "Rear-end Collision",
  "Front-end Collision",
  "Side Collision",
  "Side Rollover",
  "Rear-end Rollover",
  "Front-end Rollover",
  "General Accident",
]
```

### 2.3. Models

Place your trained models here:

```text
backend/model/
  best_binary_model.pth           # Accident vs Normal Traffic
  best_accident_types_model.pth   # 8 accident types
```

Each `.pth` is a checkpoint dictionary with at least:

- `model_state_dict`
- `class_names`
- `num_classes`
- `sequence_length`

The code reconstructs a **ResNet50 + LSTM** architecture that matches the saved `state_dict`:

- `BinaryCnnLstm` (binary model):
  - ResNet50 backbone (no final FC)
  - LSTM: input 2048, hidden 128
  - BatchNorm + 2 fully connected layers → 2 outputs
- `AccidentTypesCnnLstm` (8-class model):
  - ResNet50 backbone
  - LSTM: input 2048, hidden 64
  - MLP classifier → 8 outputs

If the checkpoint also includes `class_names`, they are used directly to label predictions.

### 2.4. Running the Backend

1. **Create/activate a Python environment** (Python 3.11 or 3.12 recommended, due to PyTorch support).

2. Install dependencies:

```bash
cd backend
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Start the FastAPI server:

```bash
python -m uvicorn main:app --reload
```

The backend will be available at:

- `http://localhost:8000`
- API docs (Swagger UI): `http://localhost:8000/docs`

---

## 3. Frontend (Next.js Dashboard)

The frontend is a **Next.js (App Router) + Tailwind CSS** dashboard that talks to the FastAPI backend.

### 3.1. Location

```text
frontend/traffic-dashboard/
```

Key files:

- `app/layout.tsx` – global layout and metadata.
- `app/page.tsx` – main dashboard UI + logic.
- `tailwind.config.mjs`, `postcss.config.mjs`, `app/globals.css` – styling setup.

### 3.2. UI Features

- **Title**: “AI Traffic Accident Detection System”
- **Sections**:
  1. **Upload Video**
     - Upload area for `.mp4`, `.avi`, `.mov`, etc.
     - Displays selected filename.
  2. **Detection Mode**
     - **Binary**: Normal Traffic vs Accident Detected.
     - **8-Class**: Detailed accident type classification.
  3. **Analyze Button**
     - Sends `file` + `mode` to `http://localhost:8000/predict` via `fetch` + `FormData`.
  4. **Video Preview**
     - Renders the uploaded video for review.
  5. **Prediction Result**
     - If predicted class is `"Normal Traffic"`:
       - Shows a green card:
         - **✅ Normal Traffic – No accident detected**
     - Otherwise:
       - Shows a red card:
         - **🚨 Traffic Incident Detected**
         - Type: `<Predicted Class>`
         - Confidence: `NN%`

### 3.3. Frontend Error Handling

- If no file is selected and user clicks Analyze:
  - Shows a message: “Please upload a video file before analyzing.”
- If the backend can’t be reached:
  - Shows: “Could not reach the backend at http://localhost:8000. Make sure the FastAPI server is running.”
- If the backend returns an error:
  - Shows the `detail` message from the FastAPI error, e.g. model load/inference issues.

### 3.4. Running the Frontend

1. Install Node dependencies:

```bash
cd frontend/traffic-dashboard
npm install
```

2. Start the dev server:

```bash
npm run dev
```

The dashboard runs at:

- `http://localhost:3000`

---

## 4. End-to-End Usage (Judges’ Flow)

1. **Start backend**:

```bash
cd backend
python -m uvicorn main:app --reload
```

2. **Start frontend**:

```bash
cd frontend/traffic-dashboard
npm run dev
```

3. Open the dashboard in a browser:

```text
http://localhost:3000
```

4. On the dashboard:
   - Upload a **5-second traffic video**.
   - Choose **Binary** or **8-Class** detection mode.
   - Click **Analyze Video**.

5. Observe:
   - The video preview.
   - The predicted class and confidence.
   - Green card for Normal Traffic, red incident card for accidents.

---

## 5. Switching / Updating Models

To replace models with new versions:

1. Retrain your models (binary and/or 8-class) using the same architecture.
2. Save checkpoints with the same format:

```python
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,        # list of strings
        "num_classes": num_classes,
        "sequence_length": 16,
        "frame_size": (224, 224, 3),
    },
    "best_accident_types_model.pth",
)
```

3. Copy the files into:

```text
backend/model/
  best_binary_model.pth
  best_accident_types_model.pth
```

4. Restart the backend server.

No frontend changes are required to use new models, as long as the API contract and class naming remain consistent.

---

## 6. Notes & Limitations

- The system currently expects:
  - 16-frame sequences.
  - 224×224 RGB frames.
  - ResNet50-style CNN backbone + LSTM head.
- If your training-time preprocessing differs greatly (different normalization, cropping, or sequence length), you may need to adjust:
  - The `_extract_and_preprocess_frames` function in `backend/predict.py`.
  - The model definitions in `backend/torch_models.py`.

Despite that, the overall structure (FastAPI + Next.js + binary/8-class modes) is designed to remain stable as the underlying models evolve.

# tarffic-ai-system
