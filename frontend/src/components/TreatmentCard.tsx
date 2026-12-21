import type { DiseaseInfo } from '../api/client'

interface Props {
  disease: DiseaseInfo
}

export default function TreatmentCard({ disease }: Props) {
  if (disease.is_healthy) {
    return (
      <div className="rounded-xl border border-leaf-300 bg-leaf-50 p-5">
        <h3 className="font-bold text-leaf-800 mb-2">✅ No disease detected</h3>
        <p className="text-sm text-gray-700 mb-3">{disease.description}</p>
        <p className="text-sm font-medium text-gray-800 mb-1">Keep it healthy:</p>
        <ul className="list-disc list-inside text-sm text-gray-600 space-y-1">
          {disease.prevention.map((p, i) => (
            <li key={i}>{p}</li>
          ))}
        </ul>
        <p className="text-sm mt-3">
          <span className="font-medium text-gray-800">Nutrition: </span>
          <span className="text-gray-600">{disease.recommended_supplement}</span>
        </p>
      </div>
    )
  }

  return (
    <div className="rounded-xl border border-amber-300 bg-amber-50 p-5">
      <h3 className="font-bold text-amber-800 mb-1">🩺 Treatment & Prevention</h3>
      <p className="text-sm text-gray-700 mb-3">{disease.description}</p>

      <p className="text-sm font-medium text-gray-800 mb-1">Prevention steps:</p>
      <ul className="list-disc list-inside text-sm text-gray-600 space-y-1 mb-3">
        {disease.prevention.map((p, i) => (
          <li key={i}>{p}</li>
        ))}
      </ul>

      <div className="rounded-lg bg-white border border-amber-200 p-3">
        <p className="text-sm font-medium text-gray-800 mb-0.5">
          💊 Recommended supplement / treatment
        </p>
        <p className="text-sm text-gray-600">{disease.recommended_supplement}</p>
      </div>
    </div>
  )
}
