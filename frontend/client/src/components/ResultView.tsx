import { DetectResponse } from "../types";

interface Props {
  result: DetectResponse;
}

export default function ResultView({ result }: Props) {
  return (
    <div className="result-view">
      <div className="result-image-container">
        <img src={result.result_url} alt="Detection result" className="result-img" />
      </div>

      <div className="detections-summary">
        <h3>Detections ({result.count})</h3>
        {result.detections.length === 0 ? (
          <p className="no-detections">No components detected.</p>
        ) : (
          <ul className="detection-list">
            {result.detections.map((d, i) => (
              <li key={i} className={`detection-item ${d.class}`}>
                <span className="detection-class">{d.class.replace(/_/g, " ")}</span>
                <span className="detection-score">{(d.confidence * 100).toFixed(1)}%</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
