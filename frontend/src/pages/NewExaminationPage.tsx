import React, { useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  Image as ImageIcon,
  Lock,
  Sparkles,
  UploadCloud,
  X,
} from 'lucide-react'
import { api } from '../api'
import { XRayViewer } from '../components/XRayViewer'
import type { DemoSample, Examination, Patient } from '../types'

interface NewExaminationPageProps {
  initialPatientId?: string
  initialXrayFile?: File | null
  initialDemoStudyId?: string
  onAnalysisComplete: (exam: Examination) => void
  onGoRegister: () => void
}

export function NewExaminationPage({
  initialPatientId,
  initialXrayFile,
  initialDemoStudyId,
  onAnalysisComplete,
  onGoRegister,
}: NewExaminationPageProps) {
  const [patients, setPatients] = useState<Patient[]>([])
  const [demoSamples, setDemoSamples] = useState<DemoSample[]>([])
  const [patientId, setPatientId] = useState(initialPatientId || '')
  const [modality, setModality] = useState('Chest X-Ray (PA/AP)')
  const [examDate, setExamDate] = useState(new Date().toISOString().slice(0, 10))
  const [indication, setIndication] = useState('')

  const [xrayFile, setXrayFile] = useState<File | null>(null)
  const [xrayPreviewUrl, setXrayPreviewUrl] = useState<string | null>(null)
  const [selectedDemo, setSelectedDemo] = useState<DemoSample | null>(null)

  const [reportFile, setReportFile] = useState<File | null>(null)
  const [reportText, setReportText] = useState('')

  const [analyzing, setAnalyzing] = useState(false)
  const [progressStep, setProgressStep] = useState(0)
  const [error, setError] = useState('')

  const xrayInputRef = useRef<HTMLInputElement>(null)
  const reportInputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    api.getPatients().then((res) => {
      setPatients(res.patients)
      if (!initialPatientId && res.patients.length > 0) {
        setPatientId(res.patients[0].patient_id)
      }
    })
    api.getDemoSamples().then((res) => {
      setDemoSamples(res.samples)
      if (initialDemoStudyId) {
        const match = res.samples.find((s) => s.study_id === initialDemoStudyId)
        if (match) applyDemoSample(match)
      }
    }).catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialPatientId, initialDemoStudyId])

  useEffect(() => {
    if (initialXrayFile) {
      handleXrayPick(initialXrayFile)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialXrayFile])

  useEffect(() => {
    return () => {
      if (xrayPreviewUrl && xrayPreviewUrl.startsWith('blob:')) {
        URL.revokeObjectURL(xrayPreviewUrl)
      }
    }
  }, [xrayPreviewUrl])

  const handleXrayPick = (file: File | undefined) => {
    if (!file) return
    if (xrayPreviewUrl && xrayPreviewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(xrayPreviewUrl)
    }
    setSelectedDemo(null)
    setXrayFile(file)
    setXrayPreviewUrl(URL.createObjectURL(file))
    setError('')
  }

  const handleReportPick = async (file: File | undefined) => {
    if (!file) return
    setReportFile(file)
    setError('')
    if (file.name.toLowerCase().endsWith('.txt') || file.type.startsWith('text/')) {
      const txt = await file.text()
      setReportText(txt)
    } else {
      setReportText(`[PDF uploaded: ${file.name} — text will be extracted automatically on Analyse]`)
    }
  }

  const applyDemoSample = (sample: DemoSample) => {
    if (xrayPreviewUrl && xrayPreviewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(xrayPreviewUrl)
    }
    setXrayFile(null)
    setReportFile(null)
    setSelectedDemo(sample)
    setXrayPreviewUrl(sample.preview_url)
    setReportText(sample.report_text)
    setIndication(`Held-out test study ${sample.study_id} (${sample.label})`)
    setError('')
  }

  const handleAnalyse = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!patientId) {
      setError('Please select a patient first.')
      return
    }
    if (!xrayFile && !selectedDemo) {
      setError('Please upload a chest X-ray image or choose one of the real held-out test cases.')
      return
    }

    setError('')
    setAnalyzing(true)
    setProgressStep(1)

    const timer1 = setTimeout(() => setProgressStep(2), 900)
    const timer2 = setTimeout(() => setProgressStep(3), 2200)
    const timer3 = setTimeout(() => setProgressStep(4), 3400)

    try {
      const fd = new FormData()
      fd.append('patient_id', patientId)
      fd.append('modality', modality)
      fd.append('exam_date', examDate)
      fd.append('clinical_indication', indication)
      if (xrayFile) {
        fd.append('xray_file', xrayFile)
      } else if (selectedDemo) {
        fd.append('demo_study_id', selectedDemo.study_id)
      }
      if (reportFile) {
        fd.append('report_file', reportFile)
      }
      // Send text only if not a placeholder for uploaded PDF
      if (reportText && !reportText.startsWith('[PDF uploaded:')) {
        fd.append('report_text_input', reportText)
      }

      const res = await api.analyzeExamination(fd)
      onAnalysisComplete(res.examination)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed')
    } finally {
      clearTimeout(timer1)
      clearTimeout(timer2)
      clearTimeout(timer3)
      setAnalyzing(false)
      setProgressStep(0)
    }
  }

  const steps = [
    'Encoding X-ray via DINOv2 ViT-B/14-reg vision encoder (448×448)',
    'Scoring cosine similarity against 368,294 clinical concepts',
    'Parsing uploaded report independently (negation-aware NLP)',
    'Comparing image vs. report findings & generating draft PDF',
  ]

  return (
    <form onSubmit={handleAnalyse} className="space-y-6">
      {/* Live Full-Screen-Styled Analysis Overlay with Vector G-RADIX Scan Animation */}
      {analyzing && (
        <div className="fixed inset-0 z-50 flex items-center justify-center overflow-hidden bg-gradient-to-br from-[#f2fbf5]/95 via-white/95 to-[#e8f6ec]/95 p-4 backdrop-blur-md">
          <div className="anim-scan-sweep pointer-events-none absolute inset-x-0 top-0 h-20 bg-gradient-to-b from-transparent via-[#45b618]/18 to-[#065f30]/25" />
          <div className="relative z-10 w-full max-w-md rounded-3xl border border-emerald-200 bg-white/95 p-7 shadow-[0_24px_65px_rgba(6,95,48,0.16)]">
            <div className="mb-5 flex flex-col items-center">
              <div className="relative overflow-hidden rounded-xl px-2 py-1">
                <img
                  src="/branding/gradix-logo-transparent.png"
                  alt="G-RADIX"
                  className="h-12 w-auto object-contain"
                />
                <div className="anim-shimmer pointer-events-none absolute inset-y-0 left-0 w-16 bg-gradient-to-r from-transparent via-white/80 to-transparent" />
              </div>
              <p className="mt-2 text-xs font-semibold text-[#08542a]">
                Analysing Chest X-Ray &amp; Report on GPU…
              </p>
            </div>
            <div className="space-y-2.5">
              {steps.map((label, idx) => {
                const n = idx + 1
                const done = progressStep > n
                const active = progressStep === n
                return (
                  <div
                    key={label}
                    className={`flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-xs transition ${
                      done
                        ? 'bg-emerald-50 text-emerald-800'
                        : active
                          ? 'bg-emerald-100/80 font-semibold text-[#065e2e] ring-1 ring-emerald-300'
                          : 'text-slate-400'
                    }`}
                  >
                    {done ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
                    ) : active ? (
                      <span className="h-4 w-4 shrink-0 animate-spin rounded-full border-2 border-[#086332] border-t-transparent" />
                    ) : (
                      <span className="h-4 w-4 shrink-0 rounded-full border border-slate-300" />
                    )}
                    <span>{label}</span>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      )}

      {/* Step 1: Patient & Examination Details */}
      <div className="rounded-xl border border-[#c7d6cd] bg-white p-5 shadow-sm">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <span className="text-[10px] font-bold tracking-wider text-[#065e2e] uppercase">
              Step 1 · Patient Context
            </span>
            <h2 className="text-sm font-bold text-slate-900">Select Patient &amp; Examination Metadata</h2>
          </div>
          <button
            type="button"
            onClick={onGoRegister}
            className="text-xs font-semibold text-[#065e2e] hover:underline"
          >
            + Register new patient
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
          <div className="md:col-span-1">
            <label className="mb-1 block text-xs font-semibold text-slate-700">Patient</label>
            <select
              required
              value={patientId}
              onChange={(e) => setPatientId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
            >
              {patients.length === 0 ? (
                <option value="">No patients registered yet</option>
              ) : (
                patients.map((p) => (
                  <option key={p.patient_id} value={p.patient_id}>
                    {p.patient_id} — {p.full_name.replace(' (Synthetic)', '')}
                  </option>
                ))
              )}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">Modality</label>
            <select
              value={modality}
              onChange={(e) => setModality(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
            >
              <option>Chest X-Ray (PA/AP)</option>
              <option>Chest X-Ray (PA + Lateral)</option>
              <option>Portable Chest X-Ray (AP)</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">Exam Date</label>
            <input
              type="date"
              value={examDate}
              onChange={(e) => setExamDate(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">Clinical Indication</label>
            <input
              value={indication}
              onChange={(e) => setIndication(e.target.value)}
              placeholder="e.g. Shortness of breath, rule out effusion"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
            />
          </div>
        </div>
      </div>

      {/* Quick Load Real Held-Out Test Cases */}
      {demoSamples.length > 0 && (
        <div className="rounded-xl border border-[#c7d6cd] bg-white p-4">
          <div className="mb-2.5 flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[#0b7a3d]" />
            <p className="text-xs font-bold text-slate-800">
              Quick Demo — Load a Real Held-Out IU X-Ray Test Case
            </p>
            <span className="text-[11px] text-slate-400">
              (Unseen during training · runs genuine live GPU inference)
            </span>
          </div>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            {demoSamples.map((s) => {
              const active = selectedDemo?.study_id === s.study_id
              return (
                <button
                  key={s.study_id}
                  type="button"
                  onClick={() => applyDemoSample(s)}
                  className={`flex items-center gap-3 rounded-lg border p-2 text-left transition ${
                    active
                      ? 'border-[#0b7a3d] bg-emerald-50/70 ring-1 ring-emerald-500/30'
                      : 'border-slate-200 bg-slate-50/50 hover:border-emerald-300 hover:bg-white'
                  }`}
                >
                  <img
                    src={s.preview_url}
                    alt={s.label}
                    className="h-12 w-12 shrink-0 rounded bg-black object-cover"
                  />
                  <div className="min-w-0">
                    <p className="truncate text-xs font-semibold text-slate-900">{s.label}</p>
                    <p className="truncate font-mono text-[10px] text-slate-500">{s.study_id}</p>
                  </div>
                </button>
              )
            })}
          </div>
        </div>
      )}

      {/* Step 2: Side-by-Side Separate Upload Workspaces */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        {/* LEFT: Chest X-Ray Upload & Live PACS Preview */}
        <div className="flex flex-col rounded-xl border border-[#c7d6cd] bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="rounded-lg bg-[#e7f8eb] p-1.5 text-[#065e2e]">
                <ImageIcon className="h-4 w-4" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-slate-900">1. Chest X-Ray Image</h3>
                <p className="text-[11px] text-slate-500">PNG / JPG · fed exclusively to the image model</p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => xrayInputRef.current?.click()}
              className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              Browse File
            </button>
            <input
              ref={xrayInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              className="hidden"
              onChange={(e) => handleXrayPick(e.target.files?.[0])}
            />
          </div>

          {xrayPreviewUrl ? (
            <div className="relative space-y-2">
              <XRayViewer
                src={xrayPreviewUrl}
                title={xrayFile?.name || selectedDemo?.label || 'Selected Radiograph'}
                subtitle={
                  selectedDemo
                    ? `Held-out test study: ${selectedDemo.study_id}`
                    : `${((xrayFile?.size || 0) / 1024).toFixed(0)} KB · Preview with live windowing`
                }
                heightClass="h-[340px]"
              />
              <button
                type="button"
                onClick={() => {
                  setXrayFile(null)
                  setSelectedDemo(null)
                  setXrayPreviewUrl(null)
                }}
                className="inline-flex items-center gap-1 text-xs font-medium text-slate-500 hover:text-rose-600"
              >
                <X className="h-3.5 w-3.5" /> Clear image
              </button>
            </div>
          ) : (
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault()
                handleXrayPick(e.dataTransfer.files?.[0])
              }}
              onClick={() => xrayInputRef.current?.click()}
              className="flex h-[340px] cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-[#fbfdfc] p-8 text-center transition hover:border-[#0b7a3d] hover:bg-emerald-50/30"
            >
              <div className="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
                <UploadCloud className="h-8 w-8 text-[#065e2e]" />
              </div>
              <p className="mt-4 text-sm font-semibold text-slate-800">
                Drag &amp; drop chest X-ray here
              </p>
              <p className="mt-1 text-xs text-slate-500">
                or click to browse · Supports PNG, JPG, JPEG
              </p>
              <p className="mt-3 rounded-full bg-slate-200/70 px-3 py-1 text-[10px] font-medium text-slate-600">
                Auto-resized to 448×448 bicubic (standardized CXR preprocessing)
              </p>
            </div>
          )}
        </div>

        {/* RIGHT: Radiology Report Upload & Text Preview */}
        <div className="flex flex-col rounded-xl border border-[#c7d6cd] bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="rounded-lg bg-blue-50 p-1.5 text-blue-700">
                <FileText className="h-4 w-4" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-slate-900">2. Existing Radiology Report (Optional)</h3>
                <p className="text-[11px] text-slate-500">PDF or TXT · parsed independently for comparison</p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => reportInputRef.current?.click()}
              className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              Upload PDF / TXT
            </button>
            <input
              ref={reportInputRef}
              type="file"
              accept=".pdf,.txt,application/pdf,text/plain"
              className="hidden"
              onChange={(e) => handleReportPick(e.target.files?.[0])}
            />
          </div>

          {reportFile && (
            <div className="mb-2.5 flex items-center justify-between rounded-lg border border-blue-200 bg-blue-50 px-3 py-2 text-xs text-blue-800">
              <span className="truncate font-medium">Attached: {reportFile.name}</span>
              <button
                type="button"
                onClick={() => {
                  setReportFile(null)
                  setReportText('')
                }}
                className="ml-2 text-blue-600 hover:text-rose-600"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          <textarea
            value={reportText}
            onChange={(e) => setReportText(e.target.value)}
            placeholder="Paste radiology report text here or upload a .pdf / .txt report above…&#10;&#10;Example: Heart size is enlarged. No focal consolidation, pleural effusion, or pneumothorax is seen."
            className="h-[340px] w-full flex-1 resize-none rounded-xl border border-slate-300 bg-slate-50/50 p-4 font-mono text-xs leading-relaxed text-slate-800 outline-none transition focus:border-[#0b7a3d] focus:bg-white focus:ring-2 focus:ring-emerald-500/20"
          />

          <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500">
            <span className="inline-flex items-center gap-1.5">
              <Lock className="h-3.5 w-3.5 text-emerald-600" />
              Report labels are <strong>never</strong> fed into the image classifier
            </span>
            <span className="font-mono tabular-nums">
              {reportText.trim() ? reportText.trim().split(/\s+/).length : 0} words
            </span>
          </div>
        </div>
      </div>

      {/* Submit Bar */}
      {error && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-medium text-rose-700">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[#c7d6cd] bg-white px-6 py-4 shadow-sm">
        <div className="text-xs text-slate-600">
          <p className="font-semibold text-slate-900">Ready for Concept-Grounded Analysis</p>
          <p className="text-[11px] text-slate-500">
            Model: <span className="font-mono">logreg_768</span> trained on{' '}
            <span className="font-mono">368K clinical concepts</span> (DINOv2 ViT-B/14-reg)
          </p>
        </div>
        <button
          type="submit"
          disabled={analyzing || (!xrayFile && !selectedDemo)}
          className="inline-flex items-center gap-2 rounded-xl bg-[#065e2e] px-7 py-3 text-sm font-bold text-white shadow-[0_8px_20px_rgba(6,94,46,0.22)] transition hover:bg-[#087439] disabled:cursor-not-allowed disabled:opacity-50"
        >
          <Sparkles className="h-4 w-4" />
          Analyse Chest X-Ray &amp; Report
        </button>
      </div>
    </form>
  )
}
