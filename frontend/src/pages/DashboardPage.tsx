import { useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ShieldCheck,
  Target,
  Upload,
  UploadCloud,
  Zap,
} from 'lucide-react'
import { api } from '../api'
import { formatConditionLabel } from '../utils/labels'
import type { DashboardSummary, Doctor } from '../types'

interface DashboardPageProps {
  doctor: Doctor
  onNewExam: () => void
  onPickFileForExam: (file: File) => void
  onRegisterPatient: () => void
  onOpenExam: (examUid: string) => void
  onOpenPatients: () => void
}

const REVIEW_BADGE: Record<string, string> = {
  approved: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
  needs_followup: 'bg-amber-50 text-amber-700 ring-amber-200',
  flagged_discrepancy: 'bg-rose-50 text-rose-700 ring-rose-200',
  pending_review: 'bg-slate-100 text-slate-600 ring-slate-200',
}

function getGreetingName(fullName: string): string {
  const cleaned = fullName.replace(/^Dr\.\s*/i, '').trim()
  return cleaned.split(/\s+/)[0] || fullName
}

export function DashboardPage({
  doctor,
  onNewExam,
  onPickFileForExam,
  onOpenExam,
  onOpenPatients,
}: DashboardPageProps) {
  const [data, setData] = useState<DashboardSummary | null>(null)
  const [loading, setLoading] = useState(true)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const fileInputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    api
      .getDashboard()
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load dashboard'))
      .finally(() => setLoading(false))
  }, [])

  const handleFile = (file: File | undefined) => {
    if (!file) return
    onPickFileForExam(file)
  }

  const c = data?.counts

  return (
    <div className="mx-auto max-w-[1160px] space-y-7 pb-6">
      {/* ===== Hero Section matching G-RADIX reference mockup ===== */}
      <section className="relative flex flex-col items-center justify-between gap-8 pt-2 lg:flex-row lg:items-center">
        {/* Left Copy */}
        <div className="relative z-10 max-w-lg text-center lg:text-left">
          <p className="text-[15px] font-medium text-slate-500">
            Welcome, {getGreetingName(doctor.full_name)}
          </p>
          <h1 className="mt-2 text-3xl leading-[1.12] font-extrabold tracking-tight text-slate-950 sm:text-4xl lg:text-[46px]">
            AI-Powered
            <br />
            <span className="text-[#065e2e]">Radiology Analysis</span>
          </h1>
          <p className="mt-4 max-w-md text-[14.5px] leading-relaxed text-slate-600">
            Analyze chest X-rays with clinical concept-grounded AI models and independent report
            comparison.
          </p>
          <div className="mx-auto mt-4 h-[4px] w-11 rounded-full bg-[#3fb619] lg:mx-0" />
        </div>

        {/* Right Crisp Radiology Showcase Graphic (transparent RGBA seamlessly on sage-mist canvas) */}
        <div className="relative flex w-full max-w-[500px] items-center justify-center lg:max-w-[540px]">
          <img
            src="/branding/gradix-hero-scans.png"
            alt="Radiology scan preview — Chest X-ray, Brain MRI, Knee radiograph"
            className="h-auto w-full max-w-[480px] object-contain drop-shadow-[0_14px_28px_rgba(6,55,28,0.12)] sm:max-w-[520px]"
          />
        </div>
      </section>

      {/* ===== Primary Dashed Upload Dropzone Card (exact mockup centerpiece) ===== */}
      <section className="rounded-[24px] border border-[#c7d6cd] bg-white p-4 shadow-[0_10px_30px_rgba(6,55,28,0.08)]">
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
          onClick={() => fileInputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-[18px] border-2 border-dashed px-4 py-8 text-center transition sm:px-6 sm:py-12 ${
            dragging
              ? 'border-[#065e2e] bg-emerald-50/90'
              : 'border-[#b9cbbd] bg-[#f4f8f5] hover:border-[#0b7a3d] hover:bg-emerald-50/50'
          }`}
        >
          <UploadCloud className="h-12 w-12 text-[#065e2e]" strokeWidth={1.75} />
          <h2 className="mt-4 text-xl font-bold tracking-tight text-slate-900">
            Upload a Radiology Scan
          </h2>
          <p className="mt-1.5 text-sm text-slate-500">
            Drag &amp; drop a file here or click to browse
          </p>

          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation()
              fileInputRef.current?.click()
            }}
            className="mt-6 inline-flex items-center gap-2 rounded-xl bg-[#065e2e] px-7 py-3 text-sm font-semibold text-white shadow-[0_8px_20px_rgba(6,94,46,0.22)] transition hover:bg-[#087439]"
          >
            <Upload className="h-4 w-4" />
            Choose File
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            className="hidden"
            onChange={(e) => handleFile(e.target.files?.[0])}
          />

          <p className="mt-5 text-xs text-slate-400">
            Supported formats: PNG, JPG, JPEG &nbsp;|&nbsp; Auto-resized to 448×448 diagnostic format
          </p>
        </div>
      </section>

      {/* ===== 3 Clean Highlight Cards (matching mockup bottom row) ===== */}
      <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {[
          {
            icon: Zap,
            title: 'Fast Analysis',
            desc: 'Get real GPU results in seconds',
          },
          {
            icon: Target,
            title: 'Concept-Grounded',
            desc: '368,294 clinical concepts from dataset',
          },
          {
            icon: ShieldCheck,
            title: 'Local & Private',
            desc: 'On-device SQLite · synthetic records',
          },
        ].map(({ icon: Icon, title, desc }) => (
          <div
            key={title}
            className="flex items-center gap-4 rounded-2xl border border-[#c7d6cd] bg-white px-5 py-4 shadow-[0_6px_20px_rgba(6,55,28,0.065)]"
          >
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl border border-emerald-200/80 bg-[#dcf5e2] text-[#0c7a36]">
              <Icon className="h-5 w-5" strokeWidth={2.2} />
            </div>
            <div>
              <p className="text-[14px] font-bold text-slate-900">{title}</p>
              <p className="text-xs text-slate-500">{desc}</p>
            </div>
          </div>
        ))}
      </section>

      {/* ===== Clean Recent Examinations & Compact Counts below the fold ===== */}
      {error && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50 px-5 py-3 text-xs text-rose-700">
          {error}
        </div>
      )}

      {!loading && data && (
        <section className="rounded-[22px] border border-[#c7d6cd] bg-white p-4 shadow-[0_8px_24px_rgba(6,55,28,0.07)] sm:p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-bold text-slate-900">Recent Examinations</h3>
              <p className="text-xs text-slate-500">
                {c?.total_patients ?? 0} patients · {c?.total_examinations ?? 0} scans ·{' '}
                {c?.pending_analyses ?? 0} pending review · {c?.completed_analyses ?? 0} completed
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onOpenPatients}
                className="rounded-xl border border-slate-200 px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:border-emerald-300 hover:text-[#065e2e]"
              >
                All Reports
              </button>
              <button
                type="button"
                onClick={onNewExam}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-50 px-3.5 py-2 text-xs font-semibold text-[#065e2e] transition hover:bg-emerald-100"
              >
                Full Analysis Form
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {data.recent_examinations.length === 0 ? (
            <p className="py-8 text-center text-xs text-slate-400">
              No examinations analysed yet. Drop a chest X-ray above to run your first scan.
            </p>
          ) : (
            <div className="-mx-1 overflow-x-auto px-1">
              <table className="w-full min-w-[540px] text-left text-xs">
                <thead className="border-b border-slate-100 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                  <tr>
                    <th className="pb-3 pr-4">Exam ID</th>
                    <th className="px-4 pb-3">Patient</th>
                    <th className="px-4 pb-3">Top AI Finding</th>
                    <th className="px-4 pb-3">Status</th>
                    <th className="pb-3 pl-4 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.recent_examinations.slice(0, 6).map((ex) => {
                    const pos = ex.image_analysis?.positive_predictions || []
                    return (
                      <tr key={ex.exam_uid} className="transition hover:bg-emerald-50/35">
                        <td className="py-3.5 pr-4">
                          <p className="font-mono font-semibold text-slate-900">{ex.exam_uid}</p>
                          <p className="text-[11px] text-slate-400">{ex.exam_date}</p>
                        </td>
                        <td className="px-4 py-3.5">
                          <p className="font-medium text-slate-800">
                            {ex.patient_name || ex.patient_id}
                          </p>
                          <p className="font-mono text-[10px] text-slate-400">{ex.patient_id}</p>
                        </td>
                        <td className="px-4 py-3.5">
                          {pos.length > 0 ? (
                            <span className="inline-flex rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-[#065e2e]">
                              {formatConditionLabel(pos[0])}
                              {pos.length > 1 ? ` +${pos.length - 1}` : ''}
                            </span>
                          ) : (
                            <span className="text-slate-400">No positive call</span>
                          )}
                        </td>
                        <td className="px-4 py-3.5">
                          {ex.has_conflict ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 text-[10px] font-semibold text-rose-700 ring-1 ring-rose-200">
                              <AlertTriangle className="h-3 w-3" /> Conflict
                            </span>
                          ) : (
                            <span
                              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[10px] font-semibold capitalize ring-1 ${
                                REVIEW_BADGE[ex.review_status] || REVIEW_BADGE.pending_review
                              }`}
                            >
                              <CheckCircle2 className="h-3 w-3" />
                              {ex.review_status.replace('_', ' ')}
                            </span>
                          )}
                        </td>
                        <td className="py-3.5 pl-4 text-right">
                          <button
                            type="button"
                            onClick={() => onOpenExam(ex.exam_uid)}
                            className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-[#065e2e] transition hover:bg-emerald-50"
                          >
                            View
                            <ArrowRight className="h-3 w-3" />
                          </button>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  )
}
