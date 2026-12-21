import { useCallback, useEffect, useState } from 'react'
import Home from './pages/Home'
import Result from './pages/Result'
import Auth from './pages/Auth'
import Dashboard from './pages/Dashboard'
import { fetchMe, getToken, listCrops, setToken } from './api/client'
import type { Crop, PredictResponse, User } from './api/client'

type View = 'scan' | 'dashboard' | 'auth'

export default function App() {
  const [user, setUser] = useState<User | null>(null)
  const [crops, setCrops] = useState<Crop[]>([])
  const [view, setView] = useState<View>('scan')
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [authChecked, setAuthChecked] = useState(false)

  // Restore session on load
  useEffect(() => {
    const token = getToken()
    if (!token) {
      setAuthChecked(true)
      return
    }
    fetchMe()
      .then((u) => {
        setUser(u)
        listCrops().then(setCrops).catch(() => {})
      })
      .catch(() => setToken(null))
      .finally(() => setAuthChecked(true))
  }, [])

  const handleAuth = useCallback((u: User) => {
    setUser(u)
    setView('scan')
    listCrops().then(setCrops).catch(() => {})
  }, [])

  const logout = useCallback(() => {
    setToken(null)
    setUser(null)
    setCrops([])
    setView('scan')
  }, [])

  const handleResult = (res: PredictResponse, file: File) => {
    setResult(res)
    setPreviewUrl(URL.createObjectURL(file))
  }

  const reset = () => {
    setResult(null)
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setPreviewUrl(null)
  }

  const navBtn = (v: View, label: string) => (
    <button
      key={v}
      onClick={() => setView(v)}
      className={`px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
        view === v ? 'bg-white/20' : 'hover:bg-white/10'
      }`}
    >
      {label}
    </button>
  )

  return (
    <div className="min-h-screen flex flex-col">
      <header className="bg-leaf-700 text-white shadow">
        <div className="max-w-3xl mx-auto px-4 py-4 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="text-2xl" aria-hidden>🍃</span>
            <div>
              <h1 className="text-xl font-bold leading-tight">LeafGuard</h1>
              <p className="text-leaf-100 text-sm">AI plant disease detection & treatment</p>
            </div>
          </div>
          <nav className="flex items-center gap-1">
            {navBtn('scan', 'Scan')}
            {user && navBtn('dashboard', 'Dashboard')}
            {user ? (
              <span className="ml-2 text-sm text-leaf-100 hidden sm:inline">
                Hi, {user.full_name.split(' ')[0]}
              </span>
            ) : (
              navBtn('auth', 'Login')
            )}
          </nav>
        </div>
      </header>

      <main className="flex-1 w-full max-w-3xl mx-auto px-4 py-8">
        {!authChecked ? null : view === 'auth' && !user ? (
          <Auth onAuth={handleAuth} onCancel={() => setView('scan')} />
        ) : view === 'dashboard' && user ? (
          <Dashboard user={user} onLogout={logout} />
        ) : result ? (
          <Result result={result} imageUrl={previewUrl} onReset={reset} />
        ) : (
          <Home onResult={handleResult} user={user} crops={crops} />
        )}
      </main>

      <footer className="text-center text-xs text-gray-500 py-6">
        LeafGuard · 39-class PlantVillage model · For guidance only — confirm serious infections with a local agronomist.
      </footer>
    </div>
  )
}
