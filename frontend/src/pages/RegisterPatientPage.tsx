import React, { useState } from 'react'
import { AlertCircle, CheckCircle2, Info, UserPlus } from 'lucide-react'
import { api } from '../api'

interface RegisterPatientPageProps {
  onRegistered: (patientId: string) => void
}

export function RegisterPatientPage({ onRegistered }: RegisterPatientPageProps) {
  const randomSuffix = () => String(Math.floor(100 + Math.random() * 899))
  const [patientId, setPatientId] = useState(`SYN-2026-${randomSuffix()}`)
  const [fullName, setFullName] = useState('')
  const [age, setAge] = useState('45')
  const [gender, setGender] = useState('Male')
  const [department, setDepartment] = useState('Pulmonology')
  const [clinicalNotes, setClinicalNotes] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setSuccess('')
    setLoading(true)
    try {
      const res = await api.registerPatient({
        patient_id: patientId.trim(),
        full_name: fullName.trim().includes('Synthetic')
          ? fullName.trim()
          : `${fullName.trim()} (Synthetic)`,
        age: Number(age),
        gender,
        department,
        clinical_notes: clinicalNotes.trim(),
      })
      setSuccess(`Patient ${res.patient.patient_id} registered successfully.`)
      setTimeout(() => onRegistered(res.patient.patient_id), 600)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to register patient')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="mx-auto max-w-2xl">
      <div className="rounded-xl border border-[#c7d6cd] bg-white p-7 shadow-sm">
        <div className="mb-6 flex items-start gap-3">
          <div className="rounded-xl bg-[#e7f8eb] p-2.5 text-[#065e2e]">
            <UserPlus className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-bold text-slate-900">Synthetic Patient Registration</h2>
            <p className="text-xs text-slate-500">
              Register a demo patient profile before uploading chest X-ray examinations.
            </p>
          </div>
        </div>

        <div className="mb-5 flex items-start gap-2 rounded-lg border border-blue-200 bg-blue-50 px-3.5 py-2.5 text-xs text-blue-800">
          <Info className="mt-0.5 h-4 w-4 shrink-0" />
          <span>
            For privacy compliance during academic demonstrations, enter{' '}
            <strong>synthetic patient details only</strong> — never real patient records or PHI.
          </span>
        </div>

        {error && (
          <div className="mb-4 flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
        {success && (
          <div className="mb-4 flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 px-3.5 py-2.5 text-xs text-emerald-700">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{success}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-semibold text-slate-700">Patient ID</label>
              <div className="flex gap-2">
                <input
                  required
                  value={patientId}
                  onChange={(e) => setPatientId(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
                />
                <button
                  type="button"
                  onClick={() => setPatientId(`SYN-2026-${randomSuffix()}`)}
                  className="shrink-0 rounded-lg border border-slate-300 px-2.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
                >
                  Auto
                </button>
              </div>
            </div>

            <div>
              <label className="mb-1 block text-xs font-semibold text-slate-700">Department</label>
              <select
                value={department}
                onChange={(e) => setDepartment(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
              >
                <option>Pulmonology</option>
                <option>Cardiology OPD</option>
                <option>Emergency Triage</option>
                <option>Cardiothoracic Surgery</option>
                <option>General Medicine</option>
                <option>Orthopedics</option>
                <option>Radiology</option>
              </select>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">
              Patient Full Name (Synthetic)
            </label>
            <input
              required
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Enter patient name"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
            />
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="mb-1 block text-xs font-semibold text-slate-700">Age (years)</label>
              <input
                type="number"
                min={0}
                max={120}
                required
                value={age}
                onChange={(e) => setAge(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-semibold text-slate-700">Gender</label>
              <select
                value={gender}
                onChange={(e) => setGender(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
              >
                <option>Male</option>
                <option>Female</option>
                <option>Other</option>
              </select>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">
              Clinical Presentation / Notes
            </label>
            <textarea
              rows={3}
              value={clinicalNotes}
              onChange={(e) => setClinicalNotes(e.target.value)}
              placeholder="Brief reason for chest radiograph (optional)"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
            />
          </div>

          <div className="flex justify-end pt-2">
            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-xl bg-[#065e2e] px-5 py-2.5 text-sm font-semibold text-white shadow-[0_6px_16px_rgba(6,94,46,0.2)] transition hover:bg-[#087439] disabled:opacity-60"
            >
              <UserPlus className="h-4 w-4" />
              {loading ? 'Registering…' : 'Register & Proceed to Examination'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
