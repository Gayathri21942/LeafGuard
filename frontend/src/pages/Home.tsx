import { useCallback, useRef, useState } from 'react'
import { predictImage } from '../api/client'
import type { Crop, PredictResponse, User } from '../api/client'

interface Props {
  onResult: (res: PredictResponse, file: File) => void
  user: User | null
  crops: Crop[]
}

export default function Home({ onResult, user, crops }: Props) {
  const [dragging, setDragging] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [cropId, setCropId] = useState<number | undefined>(undefined)
  const inputRef = useRef<HTMLInputElement>(null)

  const submit = useCallback(
    async (file: File) => {
      setError(null)
      setLoading(true)
      try {
        const res = await predictImage(file, cropId)
        onResult(res, file)
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Prediction failed')
      } finally {
        setLoading(false)
      }
    },
    [onResult, cropId],
  )

  const handleFile = (file: File | undefined | null) => {
    if (!file) return
    if (!file.type.startsWith('image/')) {
      setError('Please upload an image file (JPG, PNG, WebP).')
      return
    }
    submit(file)
  }

  return (
    <div className="space-y-6">
      <div className="text-center space-y-2">
        <h2 className="text-2xl font-bold text-leaf-800">Snap a leaf, get a diagnosis</h2>
        <p className="text-gray-600">
          Upload a clear photo of a leaf and LeafGuard will identify the disease
          and recommend treatment in seconds.
        </p>
      </div>

      {user && crops.length > 0 && (
        <div className="max-w-md mx-auto">
          <label className="block text-sm font-medium text-gray-700 mb-1">
            Link scan to crop (optional)
          </label>
          <select
            value={cropId ?? ''}
            onChange={(e) => setCropId(e.target.value ? Number(e.target.value) : undefined)}
            className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-leaf-500 focus:outline-none focus:ring-1 focus:ring-leaf-500 bg-white"
          >
            <option value="">— No crop (general scan) —</option>
            {crops.map((c) => (
              <option key={c.id} value={c.id}>
                {c.crop_name}
                {c.plot_name ? ` · ${c.plot_name}` : ''}
              </option>
            ))}
          </select>
          <p className="text-xs text-gray-400 mt-1">
            Logged in as {user.full_name} — this scan will be saved to your history.
          </p>
        </div>
      )}

      <div
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          handleFile(e.dataTransfer.files?.[0])
        }}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => e.key === 'Enter' && inputRef.current?.click()}
        className={`border-4 border-dashed rounded-2xl p-10 text-center cursor-pointer transition-colors ${
          dragging
            ? 'border-leaf-500 bg-leaf-100'
            : 'border-leaf-300 bg-white hover:border-leaf-500 hover:bg-leaf-50'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          capture="environment"
          className="hidden"
          onChange={(e) => handleFile(e.target.files?.[0])}
        />
        {loading ? (
          <div className="space-y-3">
            <div className="mx-auto h-10 w-10 animate-spin rounded-full border-4 border-leaf-500 border-t-transparent" />
            <p className="text-leaf-700 font-medium">Analyzing leaf…</p>
          </div>
        ) : (
          <>
            <div className="text-5xl mb-3" aria-hidden>📷</div>
            <p className="text-lg font-semibold text-leaf-800">
              Tap to take a photo or upload an image
            </p>
            <p className="text-sm text-gray-500 mt-1">
              Tip: fill the frame with a single leaf in daylight for best results.
            </p>
          </>
        )}
      </div>

      {error && (
        <div className="rounded-lg bg-red-50 border border-red-200 text-red-700 px-4 py-3 text-sm">
          {error}
        </div>
      )}

      <div className="grid sm:grid-cols-3 gap-4 text-sm text-gray-600">
        <div className="bg-white rounded-xl p-4 shadow-sm border">
          <div className="text-2xl mb-1">🔍</div>
          <p className="font-medium text-gray-800">39 diseases</p>
          <p>Apple to tomato — the full PlantVillage taxonomy.</p>
        </div>
        <div className="bg-white rounded-xl p-4 shadow-sm border">
          <div className="text-2xl mb-1">📊</div>
          <p className="font-medium text-gray-800">Confidence scores</p>
          <p>Top-3 predictions with honest confidence levels.</p>
        </div>
        <div className="bg-white rounded-xl p-4 shadow-sm border">
          <div className="text-2xl mb-1">💊</div>
          <p className="font-medium text-gray-800">Treatment plans</p>
          <p>Prevention steps and supplement recommendations.</p>
        </div>
      </div>
    </div>
  )
}
