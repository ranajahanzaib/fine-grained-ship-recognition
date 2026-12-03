import { RecognitionLab } from "@/components/recognition-lab";

export const dynamic = "force-dynamic";
export default function RecognitionPage() {
  return (
    <div className="page">
      <div className="eyebrow">Analysis / model inference</div>
      <div className="heading">
        <div>
          <h1>Recognition laboratory</h1>
          <p>
            Run the active local model on an indexed, preprocessed SAR sample.
          </p>
        </div>
      </div>
      <RecognitionLab />
    </div>
  );
}
