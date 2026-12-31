import type {
  ConceptAblation,
  DashboardSummary,
  DemoSample,
  Doctor,
  Examination,
  Finding,
  HealthyReference,
  ConceptLocateResult,
  CustomDiseaseResult,
  OpenVocabScreening,
  MetricsPayload,
  Patient,
  SpatialHeatmaps,
} from './types'

const TOKEN_KEY = 'clear_hospital_token'
const DOCTOR_KEY = 'clear_hospital_doctor'

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY)
}

export function getStoredDoctor(): Doctor | null {
  const raw = localStorage.getItem(DOCTOR_KEY)
  if (!raw) return null
  try {
    return JSON.parse(raw) as Doctor
  } catch {
    return null
  }
}

export function storeSession(token: string, doctor: Doctor): void {
  localStorage.setItem(TOKEN_KEY, token)
  localStorage.setItem(DOCTOR_KEY, JSON.stringify(doctor))
}

export function clearSession(): void {
  localStorage.removeItem(TOKEN_KEY)
  localStorage.removeItem(DOCTOR_KEY)
}

// Track slow/hung/unreachable backend requests so the app cleanly shows the G-RADIX refresh state
let activeSlowRequests = 0
let backendDown = false
let healthPollTimer: number | null = null

function emitNetworkState() {
  window.dispatchEvent(
    new CustomEvent('gradix:network-state', {
      detail: { stuck: backendDown || activeSlowRequests > 0 },
    })
  )
}

function startHealthRecoveryPoll() {
  if (healthPollTimer !== null) return
  healthPollTimer = window.setInterval(async () => {
    try {
      const res = await fetch('/api/health', { cache: 'no-store' })
      if (res.ok) {
        backendDown = false
        if (healthPollTimer !== null) {
          window.clearInterval(healthPollTimer)
          healthPollTimer = null
        }
        emitNetworkState()
      }
    } catch {
      // keep polling silently while staying in the clean refresh state
    }
  }, 3000)
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getStoredToken()
  const headers = new Headers(init.headers)
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }

  const isHeavy =
    path.includes('/analyze') ||
    path.includes('/ablate') ||
    path.includes('/pdf') ||
    path.includes('/heatmaps') ||
    path.includes('/concept-locate') ||
    path.includes('/open-vocab') ||
    path.includes('/custom-disease')
  const controller = new AbortController()
  const timeoutTimer = window.setTimeout(() => controller.abort(), isHeavy ? 120000 : 15000)

  // Only show the full-screen refresh overlay for normal lightweight requests that genuinely stall,
  // NEVER during long-running GPU inference (/analyze, /ablate, /heatmaps, /pdf) which show their own UI progress.
  let markedSlow = false
  const slowTimer = isHeavy
    ? null
    : window.setTimeout(() => {
        markedSlow = true
        activeSlowRequests += 1
        emitNetworkState()
      }, 8000)

  let res: Response
  try {
    res = await fetch(path, { ...init, headers, signal: controller.signal })
  } catch (err) {
    if (!isHeavy) {
      backendDown = true
      emitNetworkState()
      startHealthRecoveryPoll()
    }
    throw err
  } finally {
    window.clearTimeout(timeoutTimer)
    if (slowTimer !== null) window.clearTimeout(slowTimer)
    if (markedSlow) {
      activeSlowRequests = Math.max(0, activeSlowRequests - 1)
      emitNetworkState()
    }
  }

  if (res.status === 502 || res.status === 503 || res.status === 504) {
    backendDown = true
    emitNetworkState()
    startHealthRecoveryPoll()
    throw new Error(`Service temporarily unavailable (${res.status})`)
  }

  if (backendDown) {
    backendDown = false
    emitNetworkState()
  }

  if (res.status === 401 && path !== '/api/auth/login') {
    clearSession()
    window.dispatchEvent(new Event('clear:unauthorized'))
  }
  if (!res.ok) {
    let msg = `Request failed (${res.status})`
    try {
      const err = await res.json()
      if (err?.detail) msg = String(err.detail)
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg)
  }
  return (await res.json()) as T
}

export const api = {
  login: (email: string, password: string) =>
    request<{ token: string; doctor: Doctor }>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    }),

  logout: () => request<{ ok: boolean }>('/api/auth/logout', { method: 'POST' }),

  me: () => request<Doctor>('/api/auth/me'),

  getDashboard: () => request<DashboardSummary>('/api/dashboard/summary'),

  getDemoSamples: () => request<{ samples: DemoSample[] }>('/api/demo/samples'),

  getPatients: (q?: string) =>
    request<{ patients: Patient[] }>(
      q && q.trim() ? `/api/patients?q=${encodeURIComponent(q.trim())}` : '/api/patients'
    ),

  registerPatient: (payload: {
    patient_id: string
    full_name: string
    age: number
    gender: string
    department: string
    clinical_notes: string
  }) =>
    request<{ patient: Patient }>('/api/patients', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getPatientDetail: (patientId: string) =>
    request<{ patient: Patient; examinations: Examination[] }>(
      `/api/patients/${encodeURIComponent(patientId)}`
    ),

  getExaminations: () => request<{ examinations: Examination[] }>('/api/examinations'),

  getExamination: (examUid: string) =>
    request<{ examination: Examination }>(`/api/examinations/${encodeURIComponent(examUid)}`),

  analyzeExamination: (formData: FormData) =>
    request<{ examination: Examination }>('/api/examinations/analyze', {
      method: 'POST',
      body: formData,
    }),

  getHeatmaps: (examUid: string) =>
    request<{ exam_uid: string; heatmaps: SpatialHeatmaps }>(
      `/api/examinations/${encodeURIComponent(examUid)}/heatmaps`
    ),

  ablateConcepts: (examUid: string, excludedConceptIndices: number[]) =>
    request<{
      exam_uid: string
      concept_ablation: ConceptAblation | null
      baseline_findings: Finding[]
    }>(`/api/examinations/${encodeURIComponent(examUid)}/ablate`, {
      method: 'POST',
      body: JSON.stringify({ excluded_concept_indices: excludedConceptIndices }),
    }),

  updateReview: (
    examUid: string,
    reviewStatus: Examination['review_status'],
    reviewerNotes: string
  ) =>
    request<{ examination: Examination }>(
      `/api/examinations/${encodeURIComponent(examUid)}/review`,
      {
        method: 'PATCH',
        body: JSON.stringify({ review_status: reviewStatus, reviewer_notes: reviewerNotes }),
      }
    ),

  downloadPdf: async (examUid: string): Promise<void> => {
    const token = getStoredToken()
    const res = await fetch(`/api/examinations/${encodeURIComponent(examUid)}/pdf`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    })
    if (!res.ok) throw new Error('Failed to generate PDF draft report')
    const blob = await res.blob()
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${examUid}_CLEAR_Draft_Report.pdf`
    document.body.appendChild(a)
    a.click()
    a.remove()
    URL.revokeObjectURL(url)
  },

  getMetrics: () => request<MetricsPayload>('/api/metrics/evaluation'),

  getHealthyReference: () => request<HealthyReference>('/api/demo/healthy-reference'),

  locateConcept: (
    examUid: string,
    conceptText: string,
    preferredCondition = '',
    isCustomDisease = false
  ) =>
    request<ConceptLocateResult>(
      `/api/examinations/${encodeURIComponent(examUid)}/concept-locate`,
      {
        method: 'POST',
        body: JSON.stringify({
          concept_text: conceptText,
          preferred_condition: preferredCondition,
          is_custom_disease: isCustomDisease,
        }),
      }
    ),

  getOpenVocab: (examUid: string) =>
    request<OpenVocabScreening>(
      `/api/examinations/${encodeURIComponent(examUid)}/open-vocab`
    ),

  checkCustomDisease: (examUid: string, diseaseName: string) =>
    request<CustomDiseaseResult>(
      `/api/examinations/${encodeURIComponent(examUid)}/custom-disease`,
      {
        method: 'POST',
        body: JSON.stringify({ disease_name: diseaseName }),
      }
    ),
}
