"use client";

import { useMemo, useState } from "react";

type PredictionResponse = {
  prediction: string;
  confidence: number;
};

export default function HomePage() {
  const [file, setFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [mode, setMode] = useState<"binary" | "multi">("binary");

  const isNormalTraffic = useMemo(
    () => prediction?.prediction === "Normal Traffic",
    [prediction]
  );

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = event.target.files?.[0];
    if (!selectedFile) {
      setFile(null);
      setVideoUrl(null);
      setPrediction(null);
      return;
    }

    setError(null);
    setPrediction(null);
    setFile(selectedFile);

    const url = URL.createObjectURL(selectedFile);
    setVideoUrl(url);
  };

  const handleAnalyze = async () => {
    if (!file) {
      setError("Please upload a video file before analyzing.");
      return;
    }

    setIsAnalyzing(true);
    setError(null);
    setPrediction(null);

    try {
      const formData = new FormData();
      formData.append("file", file);
       formData.append("mode", mode);

      const response = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: formData
      });

      if (!response.ok) {
        const data = await response.json().catch(() => null);
        const message =
          data?.detail ||
          `Prediction request failed with status ${response.status}.`;
        throw new Error(message);
      }

      const result = (await response.json()) as PredictionResponse;
      setPrediction(result);
    } catch (err: unknown) {
      const message =
        err instanceof Error
          ? err.message
          : "An unexpected error occurred during prediction.";
      setError(
        message.includes("Failed to fetch")
          ? "Could not reach the backend at http://localhost:8000. Make sure the FastAPI server is running."
          : message
      );
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <main className="flex min-h-screen items-center justify-center px-4 py-10">
      <div className="w-full max-w-4xl space-y-8 rounded-2xl bg-traffic-card/80 p-8 shadow-2xl ring-1 ring-slate-700/60 backdrop-blur">
        <header className="space-y-2 text-center">
          <h1 className="text-3xl font-semibold tracking-tight text-slate-50 sm:text-4xl">
            AI Traffic Accident Detection System
          </h1>
          <p className="text-sm text-slate-300 sm:text-base">
            Upload a 5-second traffic video and let the AI classify the type of
            incident.
          </p>
        </header>

        <section className="grid gap-6 md:grid-cols-2">
          <div className="space-y-4">
            <h2 className="text-lg font-medium text-slate-100">1. Upload Video</h2>
            <label
              htmlFor="video-upload"
              className="flex cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed border-slate-600/80 bg-slate-900/40 px-4 py-6 text-center transition hover:border-traffic-accent/80 hover:bg-slate-900/70"
            >
              <span className="rounded-full bg-slate-800/70 px-3 py-1 text-xs font-semibold uppercase tracking-wide text-slate-300">
                Choose MP4 / AVI / MOV
              </span>
              <div className="space-y-1">
                <p className="text-sm font-medium text-slate-100">
                  Click to browse or drag &amp; drop
                </p>
                <p className="text-xs text-slate-400">
                  Recommended: 5-second traffic clip focused on a single scene.
                </p>
              </div>
              {file && (
                <p className="mt-1 max-w-full truncate text-xs text-slate-300">
                  Selected: <span className="font-medium">{file.name}</span>
                </p>
              )}
              <input
                id="video-upload"
                type="file"
                accept="video/mp4,video/x-m4v,video/*"
                className="hidden"
                onChange={handleFileChange}
              />
            </label>

            <div className="space-y-2 text-sm">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-300">
                Detection Mode
              </p>
              <div className="grid gap-2 sm:grid-cols-2">
                <button
                  type="button"
                  onClick={() => setMode("binary")}
                  className={`rounded-lg border px-3 py-2 text-left text-xs transition ${
                    mode === "binary"
                      ? "border-traffic-accent bg-slate-900 text-slate-50"
                      : "border-slate-700 bg-slate-900/40 text-slate-300 hover:border-slate-500"
                  }`}
                >
                  <span className="block font-semibold">Binary</span>
                  <span className="block text-[11px] text-slate-400">
                    Normal Traffic vs Accident Detected
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => setMode("multi")}
                  className={`rounded-lg border px-3 py-2 text-left text-xs transition ${
                    mode === "multi"
                      ? "border-traffic-accent bg-slate-900 text-slate-50"
                      : "border-slate-700 bg-slate-900/40 text-slate-300 hover:border-slate-500"
                  }`}
                >
                  <span className="block font-semibold">8-Class</span>
                  <span className="block text-[11px] text-slate-400">
                    Detailed accident type classification
                  </span>
                </button>
              </div>
            </div>

            <button
              type="button"
              onClick={handleAnalyze}
              disabled={!file || isAnalyzing}
              className="inline-flex w-full items-center justify-center rounded-xl bg-traffic-accent px-4 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-sky-500/30 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:bg-slate-600 disabled:text-slate-300"
            >
              {isAnalyzing ? "Analyzing..." : "Analyze Video"}
            </button>

            {error && (
              <p className="rounded-lg border border-traffic-danger/60 bg-traffic-danger/10 px-3 py-2 text-xs text-traffic-danger">
                {error}
              </p>
            )}
          </div>

          <div className="space-y-4">
            <h2 className="text-lg font-medium text-slate-100">
              2. Video Preview
            </h2>
            <div className="flex aspect-video items-center justify-center overflow-hidden rounded-xl border border-slate-700 bg-slate-900/60">
              {videoUrl ? (
                <video
                  key={videoUrl}
                  src={videoUrl}
                  controls
                  className="h-full w-full object-cover"
                />
              ) : (
                <p className="px-4 text-center text-xs text-slate-400">
                  Your uploaded video will appear here for quick review before
                  analysis.
                </p>
              )}
            </div>
          </div>
        </section>

        <section className="space-y-3">
          <h2 className="text-lg font-medium text-slate-100">
            3. Prediction Result
          </h2>
          <div className="rounded-xl border border-slate-700 bg-slate-900/70 px-4 py-4 sm:px-6">
            {prediction ? (
              <div className="space-y-2">
                <div className="flex items-center gap-2">
                  <span
                    className={`inline-flex items-center rounded-full px-2.5 py-1 text-xs font-semibold ${
                      isNormalTraffic
                        ? "bg-traffic-success/15 text-traffic-success ring-1 ring-traffic-success/40"
                        : "bg-traffic-danger/15 text-traffic-danger ring-1 ring-traffic-danger/40"
                    }`}
                  >
                    {isNormalTraffic ? "✅ Normal Traffic" : "🚨 Traffic Incident Detected"}
                  </span>
                </div>
                <div className="space-y-1 text-sm text-slate-200">
                  {isNormalTraffic ? (
                    <p>No accident detected in this clip.</p>
                  ) : (
                    <>
                      <p>
                        <span className="font-semibold">Type:</span>{" "}
                        {prediction.prediction}
                      </p>
                      <p>
                        <span className="font-semibold">Confidence:</span>{" "}
                        {(prediction.confidence * 100).toFixed(0)}%
                      </p>
                    </>
                  )}
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-400">
                Run an analysis to see the predicted accident type and
                confidence score. Until the real model is ready, predictions are
                generated by a calibrated mock classifier.
              </p>
            )}
          </div>
        </section>
      </div>
    </main>
  );
}

