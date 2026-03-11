import os
import tempfile
from typing import Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from predict import predict_video


app = FastAPI(title="AI Traffic Accident Classification System")

# Allow the Next.js frontend (http://localhost:3000) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/predict")
async def predict_endpoint(
    file: UploadFile = File(...),
    mode: str = Form("multi"),
) -> Dict[str, float | str]:
    """
    Receive an uploaded video file, save it temporarily, run prediction,
    and return the predicted class and confidence.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    mode = mode.lower()
    allowed_modes = {"binary", "multi"}
    if mode not in allowed_modes:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode '{mode}'. Allowed modes are: {', '.join(sorted(allowed_modes))}.",
        )

    # Ensure we only accept common video types; adjust as needed.
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv"}
    _, ext = os.path.splitext(file.filename.lower())
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Please upload a video file.",
        )

    try:
        # Save the uploaded video to a temporary file on disk.
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            contents = await file.read()
            tmp.write(contents)
            temp_video_path = tmp.name

        # Run prediction on the saved video.
        predicted_class, confidence, top_k = predict_video(temp_video_path, mode=mode)

        # Return the prediction in the specified format.
        return JSONResponse(
            content={
                "prediction": predicted_class,
                "confidence": round(float(confidence), 4),
                "top_k": top_k,
            }
        )
    except Exception as exc:  # pragma: no cover - generic safety net
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
    finally:
        # Clean up the temporary file if it was created.
        try:
            if "temp_video_path" in locals() and os.path.exists(temp_video_path):
                os.remove(temp_video_path)
        except OSError:
            # If deletion fails, we silently ignore since it is non-critical.
            pass

