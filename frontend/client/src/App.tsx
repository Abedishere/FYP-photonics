import { useState } from "react";
import UploadPanel from "./components/UploadPanel";
import ResultView from "./components/ResultView";
import { detectImage } from "./api";
import { DetectResponse } from "./types";

export default function App() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<DetectResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function handleFile(file: File) {
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const res = await detectImage(file);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Detection failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <header>
        <h1>MZI Component Detector</h1>
        <p className="subtitle">Upload a photonic chip image to detect heating pads and grating couplers</p>
      </header>

      <main>
        <UploadPanel onFileSelected={handleFile} loading={loading} />

        {error && <div className="error-banner">{error}</div>}

        {result && <ResultView result={result} />}
      </main>
    </div>
  );
}
