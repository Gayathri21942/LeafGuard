import { useCallback, useEffect, useState } from 'react'
import {
  createCrop,
  deleteCrop,
  listCrops,
  listScans,
} from '../api/client'
import type { Crop, Scan, User } from '../api/client'

interface Props {
  user: User
  onLogout: () => void
}

export default function Dashboard({ user, onLogout }: Props) {
  const [crops, setCrops] = useState<Crop[]>([])
  const [scans, setScans] = useState<Scan[]>([])
  const [filterCrop, setFilterCrop] = useState<number | ''>('')
  const [filterHealthy, setFilterHealthy] = useState<'' | 'true' | 'false'>('')
  const [error, setError] = useState<string | null>(null)

  // Add-crop form
  const [cropForm, setCropForm] = useState({ crop_name: '', plot_name: '', planted_date: '' })
  const [adding, setAdding] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const [c, s] = await Promise.all([
        listCrops(),
        listScans({
          crop_id: filterCrop === '' ? undefined : filterCrop,
          healthy: filterHealthy === '' ? undefined : filterHealthy === 'true',
          limit: 50,
        }),
      ])
      setCrops(c)
      setScans(s)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load dashboard')
    }
  }, [filterCrop, filterHealthy])

  useEffect(() => {
    refresh()
  }, [refresh])

  const addCrop = async (e: React.FormEvent) => {
    e.preventDefault()
    setAdding(true)
    setError(null)
    try {
      await createCrop({
        crop_name: cropForm.crop_name,
        plot_name: cropForm.plot_name || undefined,
        planted_date: cropForm.planted_date || undefined,
      })
      setCropForm({ crop_name: '', plot_name: '', planted_date: '' })
      await refresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to add crop')
    } finally {
      setAdding(false)
    }
  }

  const removeCrop = async (id: number) => {
    try {
      await deleteCrop(id)
      await refresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete crop')
    }
  }

  const input =
    'rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-leaf-500 focus:outline-none focus:ring-1 focus:ring-leaf-500'

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-leaf-800">Welcome, {user.full_name}</h2>
          <p className="text-sm text-gray-500">{user.email}{user.location ? ` · ${user.location}` : ''}</p>
        </div>
        <button onClick={onLogout} className="text-sm text-gray-500 hover:text-red-600">
          Logout
        </button>
      </div>

      {error && (
        <div className="rounded-lg bg-red-50 border border-red-200 text-red-700 px-4 py-3 text-sm">{error}</div>
      )}

      {/* Crops */}
      <section className="bg-white rounded-2xl shadow-sm border p-5">
        <h3 className="font-bold text-leaf-800 mb-3">🌱 My Crops ({crops.length})</h3>

        <form onSubmit={addCrop} className="grid sm:grid-cols-4 gap-2 mb-4">
          <input
            required
            placeholder="Crop name (e.g. Tomato)"
            value={cropForm.crop_name}
            onChange={(e) => setCropForm({ ...cropForm, crop_name: e.target.value })}
            className={input}
          />
          <input
            placeholder="Plot name (e.g. North Field)"
            value={cropForm.plot_name}
            onChange={(e) => setCropForm({ ...cropForm, plot_name: e.target.value })}
            className={input}
          />
          <input
            type="date"
            value={cropForm.planted_date}
            onChange={(e) => setCropForm({ ...cropForm, planted_date: e.target.value })}
            className={input}
          />
          <button
            type="submit"
            disabled={adding}
            className="rounded-lg bg-leaf-600 hover:bg-leaf-700 disabled:opacity-50 text-white text-sm font-medium"
          >
            {adding ? 'Adding…' : '+ Add crop'}
          </button>
        </form>

        {crops.length === 0 ? (
          <p className="text-sm text-gray-500">No crops yet — add the plants you grow to link them to scans.</p>
        ) : (
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {crops.map((c) => (
              <div key={c.id} className="rounded-xl border p-3 flex items-center justify-between">
                <div>
                  <p className="font-semibold text-gray-800">{c.crop_name}</p>
                  <p className="text-xs text-gray-500">
                    {c.plot_name || 'No plot'}
                    {c.planted_date ? ` · planted ${c.planted_date}` : ''}
                  </p>
                  <p className="text-xs text-leaf-600">{c.scan_count} scan{c.scan_count === 1 ? '' : 's'}</p>
                </div>
                <button
                  onClick={() => removeCrop(c.id)}
                  className="text-gray-300 hover:text-red-500 text-lg leading-none"
                  title="Delete crop"
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Scan history */}
      <section className="bg-white rounded-2xl shadow-sm border p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <h3 className="font-bold text-leaf-800">🩺 Scan History ({scans.length})</h3>
          <div className="flex gap-2">
            <select value={filterCrop} onChange={(e) => setFilterCrop(e.target.value ? Number(e.target.value) : '')} className={input}>
              <option value="">All crops</option>
              {crops.map((c) => (
                <option key={c.id} value={c.id}>{c.crop_name}</option>
              ))}
            </select>
            <select value={filterHealthy} onChange={(e) => setFilterHealthy(e.target.value as '' | 'true' | 'false')} className={input}>
              <option value="">All statuses</option>
              <option value="true">Healthy</option>
              <option value="false">Diseased</option>
            </select>
          </div>
        </div>

        {scans.length === 0 ? (
          <p className="text-sm text-gray-500">
            No scans yet —{' '}
            <a href="/" className="text-leaf-600 underline">scan a leaf</a>{' '}
            while logged in and it will appear here.
          </p>
        ) : (
          <div className="space-y-3">
            {scans.map((s) => (
              <div key={s.id} className="flex gap-4 rounded-xl border p-3">
                <img
                  src={`${import.meta.env.VITE_API_URL ?? ''}${s.image_url}`}
                  alt="scan"
                  className="w-16 h-16 object-cover rounded-lg border shrink-0"
                />
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${
                      s.is_healthy ? 'bg-leaf-100 text-leaf-700' : 'bg-amber-100 text-amber-700'
                    }`}>
                      {s.is_healthy ? 'Healthy' : 'Diseased'}
                    </span>
                    <p className="font-medium text-gray-800 truncate">{s.predicted_disease}</p>
                    <span className="text-xs text-gray-500">{Math.round(s.confidence_score * 100)}%</span>
                  </div>
                  <p className="text-xs text-gray-500 mt-1">
                    {s.crop_name ? `${s.crop_name} · ` : ''}
                    {new Date(s.scanned_at).toLocaleString()}
                  </p>
                  {s.treatment && (
                    <p className="text-xs text-gray-600 mt-1 line-clamp-2">💊 {s.treatment}</p>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  )
}
