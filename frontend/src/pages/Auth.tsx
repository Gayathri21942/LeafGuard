import { useState } from 'react'
import { login, signup, setToken } from '../api/client'
import type { User } from '../api/client'

interface Props {
  onAuth: (user: User) => void
  onCancel?: () => void
}

export default function Auth({ onAuth, onCancel }: Props) {
  const [mode, setMode] = useState<'login' | 'signup'>('login')
  const [form, setForm] = useState({
    full_name: '',
    email: '',
    phone_number: '',
    password: '',
    location: '',
  })
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  const set = (k: keyof typeof form) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setForm((f) => ({ ...f, [k]: e.target.value }))

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    setLoading(true)
    try {
      const res =
        mode === 'login'
          ? await login(form.email, form.password)
          : await signup({
              full_name: form.full_name,
              email: form.email,
              phone_number: form.phone_number || undefined,
              password: form.password,
              location: form.location || undefined,
            })
      setToken(res.access_token)
      onAuth(res.user)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed')
    } finally {
      setLoading(false)
    }
  }

  const input =
    'w-full rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-leaf-500 focus:outline-none focus:ring-1 focus:ring-leaf-500'

  return (
    <div className="max-w-md mx-auto bg-white rounded-2xl shadow-sm border p-6">
      <div className="flex gap-2 mb-6">
        {(['login', 'signup'] as const).map((m) => (
          <button
            key={m}
            onClick={() => {
              setMode(m)
              setError(null)
            }}
            className={`flex-1 rounded-lg py-2 text-sm font-medium transition-colors ${
              mode === m
                ? 'bg-leaf-600 text-white'
                : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
            }`}
          >
            {m === 'login' ? 'Login' : 'Register'}
          </button>
        ))}
      </div>

      <form onSubmit={submit} className="space-y-3">
        {mode === 'signup' && (
          <>
            <input required placeholder="Full name" value={form.full_name} onChange={set('full_name')} className={input} />
            <input placeholder="Phone (optional)" value={form.phone_number} onChange={set('phone_number')} className={input} />
            <input placeholder="Farm location (optional)" value={form.location} onChange={set('location')} className={input} />
          </>
        )}
        <input
          required
          type="email"
          placeholder="Email"
          value={form.email}
          onChange={set('email')}
          className={input}
        />
        <input
          required
          type="password"
          minLength={8}
          placeholder={mode === 'signup' ? 'Password (min 8 chars)' : 'Password'}
          value={form.password}
          onChange={set('password')}
          className={input}
        />

        {error && (
          <div className="rounded-lg bg-red-50 border border-red-200 text-red-700 px-3 py-2 text-sm">
            {error}
          </div>
        )}

        <button
          type="submit"
          disabled={loading}
          className="w-full rounded-lg bg-leaf-600 hover:bg-leaf-700 disabled:opacity-50 text-white font-semibold py-2.5 transition-colors"
        >
          {loading ? 'Please wait…' : mode === 'login' ? 'Login' : 'Create account'}
        </button>
      </form>

      {onCancel && (
        <button onClick={onCancel} className="w-full mt-3 text-sm text-gray-500 hover:text-gray-700">
          Continue without account
        </button>
      )}
    </div>
  )
}
