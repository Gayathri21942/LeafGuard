export interface DiseaseInfo {
  display_name: string
  crop: string
  is_healthy: boolean
  description: string
  prevention: string[]
  recommended_supplement: string
}

export interface Prediction {
  rank: number
  class_index: number
  label: string
  confidence: number
  disease: DiseaseInfo
}

export interface PredictResponse {
  filename: string
  top_predictions: Prediction[]
  top_label: string
  top_confidence: number
  healthy_confidence: number
  is_healthy_prediction: boolean
  low_confidence: boolean
  warning: string | null
}

export interface User {
  id: number
  full_name: string
  email: string
  phone_number: string | null
  location: string | null
  created_at: string
}

export interface TokenResponse {
  access_token: string
  token_type: string
  user: User
}

export interface Crop {
  id: number
  crop_name: string
  plot_name: string | null
  planted_date: string | null
  created_at: string
  scan_count: number
}

export interface Scan {
  id: number
  crop_id: number | null
  crop_name: string | null
  image_url: string
  predicted_disease: string
  confidence_score: number
  is_healthy: boolean
  treatment: string | null
  scanned_at: string
}

const API_BASE = import.meta.env.VITE_API_URL ?? ''
const TOKEN_KEY = 'leafguard_token'

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY)
}

export function setToken(token: string | null) {
  if (token) localStorage.setItem(TOKEN_KEY, token)
  else localStorage.removeItem(TOKEN_KEY)
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = {
    ...(init.headers as Record<string, string>),
  }
  const token = getToken()
  if (token) headers['Authorization'] = `Bearer ${token}`

  const res = await fetch(`${API_BASE}${path}`, { ...init, headers })
  if (!res.ok) {
    let detail = `Request failed (${res.status})`
    try {
      const body = await res.json()
      if (body.detail) {
        detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
      }
    } catch {
      // non-JSON error body
    }
    throw new Error(detail)
  }
  if (res.status === 204) return undefined as T
  return res.json()
}

// ---------------------------------------------------------------------------
// Public endpoints
// ---------------------------------------------------------------------------

export async function predictImage(file: File, cropId?: number): Promise<PredictResponse> {
  const form = new FormData()
  form.append('file', file)
  if (cropId) form.append('crop_id', String(cropId))

  const token = getToken()
  const res = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    body: form,
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  })

  if (!res.ok) {
    let detail = `Request failed (${res.status})`
    try {
      const body = await res.json()
      if (body.detail) {
        detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
      }
    } catch {
      // non-JSON error body
    }
    throw new Error(detail)
  }
  return res.json()
}

export async function checkHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/health`)
    if (!res.ok) return false
    const body = await res.json()
    return body.status === 'ok'
  } catch {
    return false
  }
}

// ---------------------------------------------------------------------------
// Auth
// ---------------------------------------------------------------------------

export async function signup(data: {
  full_name: string
  email: string
  phone_number?: string
  password: string
  location?: string
}): Promise<TokenResponse> {
  return request<TokenResponse>('/auth/signup', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
}

export async function login(email: string, password: string): Promise<TokenResponse> {
  return request<TokenResponse>('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  })
}

export async function fetchMe(): Promise<User> {
  return request<User>('/auth/me')
}

// ---------------------------------------------------------------------------
// Crops
// ---------------------------------------------------------------------------

export async function listCrops(): Promise<Crop[]> {
  return request<Crop[]>('/crops')
}

export async function createCrop(data: {
  crop_name: string
  plot_name?: string
  planted_date?: string
}): Promise<Crop> {
  return request<Crop>('/crops', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
}

export async function updateCrop(
  id: number,
  data: { crop_name?: string; plot_name?: string; planted_date?: string },
): Promise<Crop> {
  return request<Crop>(`/crops/${id}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
}

export async function deleteCrop(id: number): Promise<void> {
  return request<void>(`/crops/${id}`, { method: 'DELETE' })
}

// ---------------------------------------------------------------------------
// Scan history
// ---------------------------------------------------------------------------

export async function listScans(params?: {
  crop_id?: number
  healthy?: boolean
  disease?: string
  limit?: number
}): Promise<Scan[]> {
  const qs = new URLSearchParams()
  if (params?.crop_id) qs.set('crop_id', String(params.crop_id))
  if (params?.healthy !== undefined) qs.set('healthy', String(params.healthy))
  if (params?.disease) qs.set('disease', params.disease)
  if (params?.limit) qs.set('limit', String(params.limit))
  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  return request<Scan[]>(`/scans${suffix}`)
}
