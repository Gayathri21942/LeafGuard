import ConfidenceBar from '../components/ConfidenceBar'
import TreatmentCard from '../components/TreatmentCard'
import type { PredictResponse } from '../api/client'

interface Props {
  result: PredictResponse
  imageUrl: string | null
  onReset: () => void
}

export default function Result({ result, imageUrl, onReset }: Props) {
  const top = result.top_predictions[0]

  return (
    <div className="space-y-6">
      {result.warning && (
        <div className="rounded-lg bg-amber-50 border border-amber-300 text-amber-800 px-4 py-3 text-sm">
          ⚠️ {result.warning}
        </div>
      )}

      <div className="bg-white rounded-2xl shadow-sm border p-6">
        <div className="flex flex-col sm:flex-row gap-6">
          {imageUrl && (
            <img
              src={imageUrl}
              alt="Uploaded leaf"
              className="w-full sm:w-48 h-48 object-cover rounded-xl border"
            />
          )}
          <div className="flex-1 space-y-3">
            <div>
              <p className="text-sm text-gray-500 uppercase tracking-wide">
                Diagnosis for {top.disease.crop}
              </p>
              <h2 className="text-2xl font-bold text-leaf-800">
                {top.disease.display_name}
              </h2>
            </div>
            <div className="space-y-3">
              {result.top_predictions.map((p) => (
                <ConfidenceBar
                  key={p.rank}
                  rank={p.rank}
                  label={p.label}
                  confidence={p.confidence}
                  displayName={p.disease.display_name}
                />
              ))}
            </div>
            <p className="text-xs text-gray-400">
              Healthy-class confidence: {Math.round(result.healthy_confidence * 100)}%
            </p>
          </div>
        </div>
      </div>

      <TreatmentCard disease={top.disease} />

      <button
        onClick={onReset}
        className="w-full rounded-xl bg-leaf-600 hover:bg-leaf-700 text-white font-semibold py-3 transition-colors"
      >
        🔄 Scan another leaf
      </button>
    </div>
  )
}
