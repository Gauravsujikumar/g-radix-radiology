import { useEffect, useState } from 'react'
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  FilePlus2,
  Search,
  User,
} from 'lucide-react'
import { api } from '../api'
import { formatConditionLabel } from '../utils/labels'
import type { Examination, Patient } from '../types'

interface PatientRecordsPageProps {
  initialQuery?: string
  onOpenExam: (examUid: string) => void
  onStartExamForPatient: (patientId: string) => void
}

export function PatientRecordsPage({
  initialQuery = '',
  onOpenExam,
  onStartExamForPatient,
}: PatientRecordsPageProps) {
  const [query, setQuery] = useState(initialQuery)
  const [patients, setPatients] = useState<Patient[]>([])
  const [selected, setSelected] = useState<Patient | null>(null)
  const [exams, setExams] = useState<Examination[]>([])
  const [loading, setLoading] = useState(true)

  const loadPatients = (q?: string) => {
    setLoading(true)
    api
      .getPatients(q)
      .then((res) => {
        setPatients(res.patients)
        if (res.patients.length > 0 && !selected) {
          selectPatient(res.patients[0].patient_id)
        }
      })
      .finally(() => setLoading(false))
  }

  const selectPatient = (pid: string) => {
    api.getPatientDetail(pid).then((res) => {
      setSelected(res.patient)
      setExams(res.examinations)
    })
  }

  useEffect(() => {
    setQuery(initialQuery)
    loadPatients(initialQuery)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialQuery])

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left: Searchable Patient List */}
      <div className="rounded-xl border border-[#c7d6cd] bg-white lg:col-span-5">
        <div className="border-b border-slate-100 p-4">
          <div className="relative">
            <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              value={query}
              onChange={(e) => {
                setQuery(e.target.value)
                loadPatients(e.target.value)
              }}
              placeholder="Search patient ID, name, or department…"
              className="w-full rounded-lg border border-slate-300 py-2 pr-3 pl-9 text-xs outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
            />
          </div>
        </div>

        <div className="max-h-[600px] divide-y divide-slate-100 overflow-y-auto">
          {loading ? (
            <div className="p-6 text-center text-xs text-slate-400">Loading patients…</div>
          ) : patients.length === 0 ? (
            <div className="p-6 text-center text-xs text-slate-400">No matching patients found.</div>
          ) : (
            patients.map((p) => {
              const active = selected?.patient_id === p.patient_id
              return (
                <button
                  key={p.patient_id}
                  type="button"
                  onClick={() => selectPatient(p.patient_id)}
                  className={`flex w-full items-center justify-between px-4 py-3.5 text-left transition ${
                    active ? 'bg-emerald-50/75 ring-1 ring-inset ring-emerald-200' : 'hover:bg-slate-50'
                  }`}
                >
                  <div className="min-w-0">
                    <p className="truncate text-xs font-semibold text-slate-900">{p.full_name}</p>
                    <p className="mt-0.5 text-[11px] text-slate-500">
                      <span className="font-mono">{p.patient_id}</span> · {p.age}y {p.gender} ·{' '}
                      {p.department}
                    </p>
                  </div>
                  <div className="ml-2 flex shrink-0 items-center gap-1.5">
                    {(p.conflict_count || 0) > 0 && (
                      <span className="rounded-full bg-rose-50 px-1.5 py-0.5 text-[10px] font-semibold text-rose-700">
                        {p.conflict_count} conflict
                      </span>
                    )}
                    <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-600 tabular-nums">
                      {p.exam_count || 0} exams
                    </span>
                  </div>
                </button>
              )
            })
          )}
        </div>
      </div>

      {/* Right: Patient Details & Exam History */}
      <div className="rounded-xl border border-[#c7d6cd] bg-white lg:col-span-7">
        {!selected ? (
          <div className="flex h-full min-h-[300px] items-center justify-center p-8 text-xs text-slate-400">
            Select a patient to inspect demographics and examination history.
          </div>
        ) : (
          <div>
            <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 p-6">
              <div className="flex items-start gap-3">
                <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#e7f8eb] text-[#065e2e]">
                  <User className="h-5 w-5" />
                </div>
                <div>
                  <h3 className="text-base font-bold text-slate-900">{selected.full_name}</h3>
                  <p className="font-mono text-xs text-slate-500">
                    {selected.patient_id} · {selected.age} yrs · {selected.gender} ·{' '}
                    {selected.department}
                  </p>
                  {selected.clinical_notes && (
                    <p className="mt-2 max-w-lg text-xs text-slate-600">{selected.clinical_notes}</p>
                  )}
                </div>
              </div>
              <button
                type="button"
                onClick={() => onStartExamForPatient(selected.patient_id)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#065e2e] px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-[#087439]"
              >
                <FilePlus2 className="h-3.5 w-3.5" />
                New Examination
              </button>
            </div>

            <div className="p-6">
              <h4 className="mb-3 text-xs font-bold tracking-wider text-slate-500 uppercase">
                Examination &amp; Analysis History ({exams.length})
              </h4>
              {exams.length === 0 ? (
                <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50/60 p-8 text-center text-xs text-slate-500">
                  No examinations recorded for this patient yet. Click{' '}
                  <strong>New Examination</strong> to upload a chest X-ray and report.
                </div>
              ) : (
                <div className="space-y-3">
                  {exams.map((ex) => (
                    <div
                      key={ex.exam_uid}
                      className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 p-4 transition hover:border-emerald-300"
                    >
                      <div className="flex items-center gap-3">
                        {ex.xray_url && (
                          <img
                            src={ex.xray_url}
                            alt={ex.exam_uid}
                            className="h-14 w-14 rounded-lg border border-slate-800 bg-black object-cover"
                          />
                        )}
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-xs font-bold text-slate-900">
                              {ex.exam_uid}
                            </span>
                            {ex.has_conflict ? (
                              <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2 py-0.5 text-[10px] font-semibold text-rose-700">
                                <AlertTriangle className="h-3 w-3" /> Conflict Flag
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-medium text-emerald-700">
                                <CheckCircle2 className="h-3 w-3" /> No Conflict
                              </span>
                            )}
                          </div>
                          <p className="mt-0.5 text-[11px] text-slate-500">
                            {ex.exam_date} · {ex.modality} · Reviewed: {ex.review_status.replace('_', ' ')}
                          </p>
                          <p className="mt-1 text-[11px] text-slate-700">
                            <strong>AI Positive:</strong>{' '}
                            {(ex.image_analysis?.positive_predictions || []).map(formatConditionLabel).join(', ') || 'None'}
                          </p>
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => onOpenExam(ex.exam_uid)}
                        className="inline-flex items-center gap-1 rounded-xl bg-[#065e2e] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#087439]"
                      >
                        Open Analysis
                        <ArrowRight className="h-3 w-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
