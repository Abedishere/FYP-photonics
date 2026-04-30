export interface Detection {
  class: string;
  confidence: number;
}

export interface DetectResponse {
  result_filename: string;
  result_url: string;
  detections: Detection[];
  count: number;
}
