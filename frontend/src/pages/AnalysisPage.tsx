import { useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  FileText,
  FlaskConical,
  GitCompare,
  MapPin,
  ShieldCheck,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
} from 'lucide-react'
import { api } from '../api'
import { XRayViewer, type XRayPin } from '../components/XRayViewer'
import { formatConditionLabel } from '../utils/labels'
import type {
  ConceptAblation,
  ConceptLocateResult,
  Examination,
  Finding,
  HealthyReference,
  OpenVocabScreening,
  SpatialHeatmaps,
} from '../types'

interface AnalysisPageProps {
  examUid: string
  originLabel?: string
  onBack: () => void
}

type TabKey = 'findings' | 'concepts' | 'healthy' | 'compare' | 'signoff'

const TAB_LABELS: Record<TabKey, string> = {
  findings: 'Findings',
  concepts: 'Concepts',
  healthy: 'Healthy vs Scan',
  compare: 'Report',
  signoff: 'Sign-Off',
}

export function AnalysisPage({ examUid, originLabel = 'Dashboard', onBack }: AnalysisPageProps) {
  const [exam, setExam] = useState<Examination | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [tab, setTab] = useState<TabKey>('findings')
  const [tabHistory, setTabHistory] = useState<TabKey[]>([])
  // Interactive concept-click pin localization & sub-view toggle (eliminates long scroll!)
  const [activeConceptLocate, setActiveConceptLocate] = useState<ConceptLocateResult | null>(null)
  const [locatingConcept, setLocatingConcept] = useState<string>('')
  const [conceptView, setConceptView] = useState<'condition' | 'bank'>('condition')

  const goToTab = (next: TabKey) => {
    if (next === tab) return
    if (next !== 'concepts' && next !== 'healthy') {
      setActiveConceptLocate(null)
    }
    setTabHistory((prev) => [...prev, tab])
    setTab(next)
  }

  const handleBack = () => {
    if (activeConceptLocate) {
      setActiveConceptLocate(null)
      return
    }
    if (tabHistory.length > 0) {
      const prevTab = tabHistory[tabHistory.length - 1]
      setTabHistory((prev) => prev.slice(0, -1))
      setTab(prevTab)
      return
    }
    if (tab !== 'findings') {
      setTab('findings')
      return
    }
    onBack()
  }

  const backLabel = activeConceptLocate
    ? `Back to ${TAB_LABELS[tab]}`
    : tabHistory.length > 0
      ? `Back to ${TAB_LABELS[tabHistory[tabHistory.length - 1]]}`
      : tab !== 'findings'
        ? 'Back to Findings'
        : `Back to ${originLabel}`

  const [selectedCond, setSelectedCond] = useState<string>('')
  const [heatmaps, setHeatmaps] = useState<SpatialHeatmaps | null>(null)
  const [heatmapVisible, setHeatmapVisible] = useState<boolean>(true)
  const [contourVisible, setContourVisible] = useState<boolean>(true)
  const [pinsVisible, setPinsVisible] = useState<boolean>(true)
  const [showAll14, setShowAll14] = useState<boolean>(false)

  // Healthy reference comparison state
  const [healthyRef, setHealthyRef] = useState<HealthyReference | null>(null)
  const [healthyContours, setHealthyContours] = useState<boolean>(true)
  const [openVocab, setOpenVocab] = useState<OpenVocabScreening | null>(null)

  // Research ablation (collapsed inside Sign-Off & Audit)
  const [showAblation, setShowAblation] = useState(false)
  const [checkedConcepts, setCheckedConcepts] = useState<number[]>([])
  const [ablating, setAblating] = useState(false)
  const [ablation, setAblation] = useState<ConceptAblation | null>(null)

  // Sign-off state
  const [reviewStatus, setReviewStatus] =
    useState<Examination['review_status']>('pending_review')
  const [reviewNotes, setReviewNotes] = useState('')
  const [savingReview, setSavingReview] = useState(false)
  const [reviewSavedMsg, setReviewSavedMsg] = useState('')

  useEffect(() => {
    setLoading(true)
    setActiveConceptLocate(null)
    api.getHealthyReference().then(setHealthyRef).catch(() => {})
    setOpenVocab(null)
    api.getOpenVocab(examUid).then(setOpenVocab).catch(() => {})
    api
      .getExamination(examUid)
      .then((res) => {
        const ex = res.examination
        setExam(ex)
        setReviewStatus(ex.review_status)
        setReviewNotes(ex.reviewer_notes || '')

        const findings = ex.image_analysis?.findings || []
        const keyFinding =
          findings.find(
            (f) => f.predicted_positive && f.is_primary_supported && f.condition !== 'No Finding'
          ) ||
          findings.find((f) => f.predicted_positive && f.condition !== 'No Finding') ||
          findings.find((f) => f.condition !== 'No Finding') ||
          findings[0]
        if (keyFinding) setSelectedCond(keyFinding.condition)

        if (
          ex.image_analysis?.heatmaps?.method ===
            'anatomy_masked_densenet121_gradcam_pspnet' &&
          ex.image_analysis?.heatmaps?.hotspots
        ) {
          setHeatmaps(ex.image_analysis.heatmaps)
        } else {
          api
            .getHeatmaps(ex.exam_uid)
            .then((hmRes) => setHeatmaps(hmRes.heatmaps))
            .catch(() => {})
        }
      })
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load examination'))
      .finally(() => setLoading(false))
  }, [examUid])

  // Always show a meaningful ranked differential (all flagged positives first,
  // filled up to 4 cards with the next highest-probability primary conditions so it's never just 1 lonely card)
  const displayFindings: Finding[] = useMemo(() => {
    const all = (exam?.image_analysis?.findings || []).filter(
      (f) => f.condition !== 'No Finding'
    )
    const positives = all
      .filter((f) => f.predicted_positive)
      .sort((a, b) => Number(b.is_primary_supported) - Number(a.is_primary_supported) || b.probability - a.probability)

    const seen = new Set(positives.map((f) => f.condition))
    const runnerUps = all
      .filter((f) => !seen.has(f.condition))
      .sort((a, b) => Number(b.is_primary_supported) - Number(a.is_primary_supported) || b.probability - a.probability)

    return [...positives, ...runnerUps].slice(0, Math.max(4, Math.min(6, positives.length)))
  }, [exam])

  // Clicking ANY clinical concept points directly to the exact pixel peak on the X-ray
  // and shows the Healthy vs Patient comparison strictly inside the Concepts tab.
  const handleLocateConcept = async (
    conceptText: string,
    preferredCondition = '',
    isCustom = false,
    keepSelectedTabCond = false
  ) => {
    if (!exam) return
    if (tab !== 'concepts') {
      setTabHistory((prev) => [...prev, tab])
      setTab('concepts')
    }
    setLocatingConcept(conceptText)
    try {
      const res = await api.locateConcept(exam.exam_uid, conceptText, preferredCondition || selectedCond, isCustom)
      setActiveConceptLocate(res)
      // Don't overwrite the user's clicked condition pill (fixes Lung Opacity snapping back to Atelectasis!)
      if (!keepSelectedTabCond && res.matched_condition) {
        setSelectedCond(res.matched_condition)
      }
      setHeatmapVisible(true)
      setPinsVisible(true)
    } catch {
      // keep UI calm if request fails
    } finally {
      setLocatingConcept('')
    }
  }

  // Auto-load the first supporting concept comparison as soon as the user opens Concepts
  useEffect(() => {
    if (tab !== 'concepts' || !exam || activeConceptLocate || locatingConcept) return
    const cond = selectedCond || displayFindings[0]?.condition || ''
    const firstSupport =
      (exam.image_analysis?.per_prediction_concept_contributions?.[cond] || []).find(
        (c) => c.direction === 'supports'
      )?.concept ||
      exam.image_analysis?.top_retrieved_concepts?.[0]?.concept ||
      ''
    if (firstSupport) {
      handleLocateConcept(firstSupport, cond, false, true)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab, exam, selectedCond])

  // Place crisp numbered pins on flagged primary findings (or active clicked concept pin!)
  const xrayPins: XRayPin[] = useMemo(() => {
    if (activeConceptLocate) {
      if (!activeConceptLocate.pin) return []
      return [
        {
          id: 1,
          label: `${activeConceptLocate.matched_condition}`,
          score: activeConceptLocate.patient_score ?? undefined,
          x_pct: activeConceptLocate.pin.x_pct,
          y_pct: activeConceptLocate.pin.y_pct,
          region: activeConceptLocate.pin.region,
          active: true,
          color: 'rose',
        },
      ]
    }
    if (!heatmaps?.hotspots) return []
    const primaryPositives = displayFindings.filter(
      (f) => f.predicted_positive && f.is_primary_supported
    )
    const selectedObj = displayFindings.find((f) => f.condition === selectedCond)
    const targets = new Map<string, Finding>()
    primaryPositives.forEach((f) => targets.set(f.condition, f))
    if (selectedObj && !targets.has(selectedObj.condition)) {
      targets.set(selectedObj.condition, selectedObj)
    }
    if (targets.size === 0 && displayFindings[0]) {
      targets.set(displayFindings[0].condition, displayFindings[0])
    }

    const out: XRayPin[] = []
    targets.forEach((f) => {
      const cardIdx = displayFindings.findIndex((x) => x.condition === f.condition)
      const pts = heatmaps.hotspots?.[f.condition]
      if (pts && pts.length > 0) {
        const pt = pts[0]
        out.push({
          id: cardIdx >= 0 ? cardIdx + 1 : out.length + 1,
          label: f.condition,
          score: f.probability,
          x_pct: pt.x_pct,
          y_pct: pt.y_pct,
          region: pt.region,
          active: selectedCond === f.condition,
          color: f.predicted_positive ? (f.is_primary_supported ? 'rose' : 'amber') : 'teal',
        })
      }
    })
    return out
  }, [heatmaps, displayFindings, selectedCond, activeConceptLocate])

  // Zero-shot radiographic pattern hint derived STRICTLY from image-retrieved clinical concepts
  // (NEVER uses uploaded report text). Flags TB-like upper-lobe cavitary/nodular patterns honestly
  // because Tuberculosis is outside the 14 supervised classifier output classes.
  const zeroShotTbAlert = useMemo(() => {
    const concepts = exam?.image_analysis?.top_retrieved_concepts || []
    if (concepts.length === 0) return null
    const explicit = concepts.filter((c) => /\b(tubercul|miliary|tb)\b/i.test(c.concept))
    const cavitary = concepts.filter((c) => /cavitat|cavitary|\bcavity\b/i.test(c.concept))
    const upper = concepts.filter((c) => /upper lobe|\bapex\b|\bapices\b|\bapical\b|upper zone/i.test(c.concept))
    const nodularOrFibro = concepts.filter((c) => /nodular|fibro|architectural distortion|granulom|tree-in-bud/i.test(c.concept))
    const upperCavitary = cavitary.filter((c) => /upper|apex|apices|apical/i.test(c.concept))

    const triggered =
      explicit.length >= 1 ||
      upperCavitary.length >= 1 ||
      (upper.length >= 2 && nodularOrFibro.length >= 2)
    if (!triggered) return null

    const seen = new Set<number>()
    const evidence = [...explicit, ...upperCavitary, ...cavitary, ...nodularOrFibro, ...upper].filter((c) => {
      if (seen.has(c.concept_idx)) return false
      seen.add(c.concept_idx)
      return true
    }).slice(0, 3)
    return {
      title: 'Possible Pulmonary Tuberculosis (TB) Pattern',
      evidence,
    }
  }, [exam])

  const allSortedFindings = useMemo(() => {
    return [...(exam?.image_analysis?.findings || [])].sort(
      (a, b) => Number(b.predicted_positive) - Number(a.predicted_positive) || b.probability - a.probability
    )
  }, [exam])

  const handleRunAblation = async () => {
    if (checkedConcepts.length === 0 || !exam) return
    setAblating(true)
    try {
      const res = await api.ablateConcepts(exam.exam_uid, checkedConcepts)
      setAblation(res.concept_ablation)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Ablation failed')
    } finally {
      setAblating(false)
    }
  }

  const handleSaveReview = async () => {
    if (!exam) return
    setSavingReview(true)
    setReviewSavedMsg('')
    try {
      const res = await api.updateReview(exam.exam_uid, reviewStatus, reviewNotes)
      setExam(res.examination)
      setReviewSavedMsg('Saved and updated in draft PDF.')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to save review')
    } finally {
      setSavingReview(false)
    }
  }

  if (loading) {
    return (
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="h-[540px] animate-pulse rounded-2xl border border-[#c7d6cd] bg-white xl:col-span-6" />
        <div className="h-[540px] animate-pulse rounded-2xl border border-[#c7d6cd] bg-white xl:col-span-6" />
      </div>
    )
  }

  if (error && !exam) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-700">
        {error}
      </div>
    )
  }

  if (!exam || !exam.image_analysis) return null

  const imgAI = exam.image_analysis
  const rptAI = exam.report_analysis
  const cmp = exam.comparison
  const posCount = imgAI.findings.filter(
    (f) => f.predicted_positive && f.condition !== 'No Finding'
  ).length
  const conflicts = cmp?.summary_counts.conflicting || 0
  const activeOverlayUrl = activeConceptLocate?.overlay_url
    ? activeConceptLocate.overlay_url
    : selectedCond
      ? heatmaps?.overlay_urls[selectedCond] || null
      : null
  const topFinding = displayFindings[0]

  const getReportMatchBadge = (condition: string) => {
    if (!rptAI?.cleaned_report) return null
    const raw = rptAI.labels_raw?.[condition]
    if (raw === 1) {
      return { text: 'Matches report', cls: 'bg-emerald-50 text-emerald-700 ring-emerald-200' }
    }
    if (raw === 0) {
      return { text: 'Report says NO', cls: 'bg-rose-50 text-rose-700 ring-rose-200' }
    }
    if (raw === -1) {
      return { text: 'Report uncertain', cls: 'bg-amber-50 text-amber-800 ring-amber-200' }
    }
    return { text: 'Not in report', cls: 'bg-slate-100 text-slate-600 ring-slate-200' }
  }

  // Active condition concept breakdown for Clinical Concepts tab
  const condContribs = selectedCond
    ? imgAI.per_prediction_concept_contributions[selectedCond] || []
    : []
  const supportingConcepts = condContribs.filter((c) => c.direction === 'supports').slice(0, 6)
  const opposingConcepts = condContribs.filter((c) => c.direction === 'opposes').slice(0, 4)
  const maxAbsContrib = Math.max(
    0.001,
    ...condContribs.map((c) => Math.abs(c.contribution_score))
  )
  const topBankConcepts = imgAI.top_retrieved_concepts || []
  const maxBankSim = Math.max(0.01, ...topBankConcepts.map((c) => Math.abs(c.similarity)))

  const compareRows = cmp
    ? [...cmp.conflicting, ...cmp.in_both, ...cmp.image_only, ...cmp.report_only]
    : []

  return (
    <div className="mx-auto max-w-[1440px] space-y-5">
      {/* Slim Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#c7d6cd] bg-white px-5 py-3 shadow-[0_4px_16px_rgba(6,55,28,0.06)]">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={handleBack}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[#c7d6cd] bg-[#f4f8f5] px-3 py-1.5 text-xs font-semibold text-[#065e2e] transition hover:bg-emerald-50"
            title={backLabel}
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>{backLabel}</span>
          </button>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-sm font-bold text-slate-900">
                {exam.patient_name || exam.patient_id}
              </h2>
              <span className="font-mono text-xs text-slate-400">· {exam.exam_uid}</span>
              <span className="text-xs text-slate-400">· {exam.exam_date}</span>
            </div>
            {exam.clinical_indication && (
              <p className="text-xs text-slate-500">{exam.clinical_indication}</p>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          {conflicts > 0 ? (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-rose-50 px-3 py-1 text-xs font-semibold text-rose-700 ring-1 ring-rose-200">
              <AlertTriangle className="h-3.5 w-3.5" />
              {conflicts} Report Mismatch{conflicts > 1 ? 'es' : ''}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-700 ring-1 ring-emerald-200">
              <CheckCircle2 className="h-3.5 w-3.5" />
              No Conflict
            </span>
          )}
          <button
            type="button"
            onClick={() => api.downloadPdf(exam.exam_uid)}
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#065e2e] px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-[#087439]"
          >
            <Download className="h-3.5 w-3.5" />
            Download PDF
          </button>
        </div>
      </div>

      {/* Full-Width Side-by-Side HEALTHY vs INFECTED Comparison Mode */}
      {tab === 'healthy' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#c7d6cd] bg-white px-5 py-3 shadow-sm">
            <div className="flex flex-wrap items-center gap-2">
              {(
                [
                  ['findings', 'Findings', Sparkles],
                  ['concepts', 'Concepts', BrainCircuit],
                  ['compare', `Report${conflicts > 0 ? ` (${conflicts})` : ''}`, GitCompare],
                  ['signoff', 'Sign-Off', ShieldCheck],
                ] as const
              ).map(([key, label, Icon]) => {
                const active = key === 'concepts'
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => goToTab(key)}
                    className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition ${
                      active
                        ? 'bg-[#065e2e] text-white shadow-sm'
                        : 'text-slate-600 hover:bg-emerald-50/70 hover:text-[#065e2e]'
                    }`}
                  >
                    <Icon className={`h-3.5 w-3.5 ${active ? 'text-[#7df04a]' : 'text-slate-400'}`} />
                    {label}
                  </button>
                )
              })}
            </div>
            <span className="text-[11px] text-slate-500">
              Visual comparison: verified healthy reference vs. current scan
            </span>
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            {/* LEFT: Verified Healthy Normal X-Ray */}
            <div className="space-y-2">
              <div className="flex items-center justify-between rounded-xl border border-emerald-200 bg-emerald-50/80 px-4 py-2 text-xs">
                <span className="inline-flex items-center gap-1.5 font-bold text-[#065e2e]">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  Healthy Reference X-Ray (Normal)
                </span>
                <span className="font-mono text-[11px] font-semibold text-emerald-800">
                  {healthyRef?.cardiothoracic_ratio != null
                    ? `CTR ${healthyRef.cardiothoracic_ratio.toFixed(2)} · Normal`
                    : 'Normal PA'}
                </span>
              </div>
              <XRayViewer
                src={healthyRef?.image_url || null}
                title={healthyRef ? `Healthy PA · ${healthyRef.study_id}` : 'Healthy Reference'}
                subtitle="Verified normal lungs & heart silhouette (max disease score 3.9%)"
                heightClass="h-[calc(100vh-18rem)] min-h-[360px] max-h-[480px]"
                contourSrc={healthyRef?.contour_url || null}
                contourVisible={healthyContours}
                onToggleContour={() => setHealthyContours((v) => !v)}
              />
            </div>

            {/* RIGHT: Current Patient X-Ray */}
            <div className="space-y-2">
              <div className="flex items-center justify-between rounded-xl border border-rose-200 bg-rose-50/80 px-4 py-2 text-xs">
                <span className="inline-flex items-center gap-1.5 font-bold text-rose-800">
                  <AlertTriangle className="h-4 w-4 text-rose-600" />
                  Current Patient Scan ({posCount > 0 ? `${posCount} flagged` : 'Review'})
                </span>
                <span className="font-mono text-[11px] font-semibold text-rose-800">
                  {heatmaps?.anatomy?.cardiothoracic_ratio != null
                    ? `CTR ${heatmaps.anatomy.cardiothoracic_ratio.toFixed(2)} · ${heatmaps.anatomy.ctr_status.split(' ')[0]}`
                    : 'Check view'}
                </span>
              </div>
              <XRayViewer
                src={exam.xray_url}
                title={exam.xray_filename || exam.exam_uid}
                subtitle={`Showing: ${selectedCond || 'Overall'} · click a row below to highlight`}
                heightClass="h-[460px]"
                overlaySrc={activeOverlayUrl}
                overlayLabel={selectedCond}
                overlayVisible={heatmapVisible}
                onToggleOverlay={() => setHeatmapVisible((v) => !v)}
                contourSrc={heatmaps?.anatomy?.contour_url || null}
                contourVisible={contourVisible}
                onToggleContour={() => setContourVisible((v) => !v)}
                pins={xrayPins}
                pinsVisible={pinsVisible}
                onTogglePins={() => setPinsVisible((v) => !v)}
              />
            </div>
          </div>

          {/* Key Differences Comparison Table */}
          <div className="overflow-hidden rounded-2xl border border-[#c7d6cd] bg-white shadow-sm">
            <div className="border-b border-slate-100 px-5 py-3.5">
              <h3 className="text-sm font-bold text-slate-900">
                Key Differences: Healthy Reference vs. Current Scan
              </h3>
              <p className="text-[11px] text-slate-500">
                Click any condition row to highlight that exact region on the patient X-ray above.
                Reference study ({healthyRef?.study_id || 'IU X-Ray'}) is for visual comparison only.
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-100 bg-slate-50 text-[10px] font-bold tracking-wider text-slate-500 uppercase">
                  <tr>
                    <th className="px-5 py-3">Measurement / Condition</th>
                    <th className="px-4 py-3 text-emerald-700">Healthy Reference</th>
                    <th className="px-4 py-3 text-slate-800">Current Patient</th>
                    <th className="px-4 py-3">Difference</th>
                    <th className="px-5 py-3 text-right">Interpretation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {/* Real Cardiothoracic Ratio Row */}
                  <tr
                    onClick={() => {
                      setActiveConceptLocate(null)
                      setSelectedCond('Cardiomegaly')
                      setHeatmapVisible(true)
                    }}
                    className="cursor-pointer bg-emerald-50/25 hover:bg-emerald-50/60"
                  >
                    <td className="px-5 py-3 font-bold text-slate-900">
                      Cardiothoracic Ratio (Heart / Lung Width)
                    </td>
                    <td className="px-4 py-3 font-mono font-semibold text-emerald-700">
                      {healthyRef?.cardiothoracic_ratio?.toFixed(3) ?? '—'} (Normal &lt; 0.50)
                    </td>
                    <td className="px-4 py-3 font-mono font-semibold text-slate-900">
                      {heatmaps?.anatomy?.cardiothoracic_ratio?.toFixed(3) ?? 'N/A'}
                    </td>
                    <td className="px-4 py-3 font-mono font-bold">
                      {healthyRef?.cardiothoracic_ratio != null &&
                      heatmaps?.anatomy?.cardiothoracic_ratio != null
                        ? `${heatmaps.anatomy.cardiothoracic_ratio - healthyRef.cardiothoracic_ratio >= 0 ? '+' : ''}${(heatmaps.anatomy.cardiothoracic_ratio - healthyRef.cardiothoracic_ratio).toFixed(3)}`
                        : '—'}
                    </td>
                    <td className="px-5 py-3 text-right">
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold ${
                          (heatmaps?.anatomy?.cardiothoracic_ratio ?? 0) >= 0.5
                            ? 'bg-rose-50 text-rose-700 ring-1 ring-rose-200'
                            : 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200'
                        }`}
                      >
                        {heatmaps?.anatomy?.ctr_status || 'Check frontal view'}
                      </span>
                    </td>
                  </tr>

                  {/* Per-Condition Probability Comparison (7-hospital model where available) */}
                  {displayFindings.map((f) => {
                    const hScore = healthyRef?.probabilities?.[f.condition]
                    const pScore = heatmaps?.probabilities?.[f.condition] ?? f.probability
                    const diff = hScore != null ? (pScore - hScore) * 100 : null
                    const elevated = diff != null ? diff >= 20 : f.predicted_positive
                    return (
                      <tr
                        key={f.condition}
                        onClick={() => {
                          setActiveConceptLocate(null)
                          setSelectedCond(f.condition)
                          setHeatmapVisible(true)
                        }}
                        className={`cursor-pointer transition hover:bg-emerald-50/40 ${
                          selectedCond === f.condition ? 'bg-emerald-50/50' : ''
                        }`}
                      >
                        <td className="px-5 py-3 font-semibold text-slate-900">{formatConditionLabel(f.condition)}</td>
                        <td className="px-4 py-3 font-mono text-emerald-700">
                          {hScore != null ? `${(hScore * 100).toFixed(1)}%` : '—'}
                        </td>
                        <td className="px-4 py-3 font-mono font-bold text-slate-900">
                          {(pScore * 100).toFixed(1)}%
                        </td>
                        <td className="px-4 py-3 font-mono font-bold">
                          {diff != null ? (
                            <span className={elevated ? 'text-rose-600' : 'text-slate-600'}>
                              {diff >= 0 ? '+' : ''}
                              {diff.toFixed(1)}%
                            </span>
                          ) : (
                            '—'
                          )}
                        </td>
                        <td className="px-5 py-3 text-right">
                          <span
                            className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold ${
                              elevated
                                ? 'bg-rose-50 text-rose-700 ring-1 ring-rose-200'
                                : 'bg-slate-100 text-slate-600'
                            }`}
                          >
                            {elevated ? 'Elevated vs healthy' : 'Close to healthy'}
                          </span>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Locked Split-Pane View: LEFT X-Ray stays 100% frozen in place; ONLY RIGHT pane scrolls */}
      {tab !== 'healthy' && (
      <div className="grid grid-cols-1 gap-6 xl:h-[calc(100vh-11.25rem)] xl:grid-cols-12 xl:overflow-hidden">
        {/* LEFT: 100% Static Annotated X-Ray With Numbered Pins */}
        <div className="xl:col-span-6">
          <div className="space-y-2.5">
            <XRayViewer
              src={exam.xray_url}
              title={exam.xray_filename || exam.exam_uid}
              subtitle={
                selectedCond
                  ? `Showing: ${formatConditionLabel(selectedCond)}${heatmaps?.peak_regions[selectedCond] ? ` · ${heatmaps.peak_regions[selectedCond]}` : ''}`
                  : 'Chest radiograph'
              }
              heightClass="h-[460px]"
              overlaySrc={activeOverlayUrl}
              overlayLabel={selectedCond}
              overlayVisible={heatmapVisible}
              onToggleOverlay={() => setHeatmapVisible((v) => !v)}
              contourSrc={heatmaps?.anatomy?.contour_url || null}
              contourVisible={contourVisible}
              onToggleContour={() => setContourVisible((v) => !v)}
              pins={xrayPins}
              pinsVisible={pinsVisible}
              onTogglePins={() => setPinsVisible((v) => !v)}
              onSelectPin={(label) => {
                setActiveConceptLocate(null)
                setSelectedCond(label)
                setHeatmapVisible(true)
              }}
            />

            {/* Non-frontal / Lateral X-Ray Detection Warning */}
            {heatmaps?.anatomy?.view_warning && (
              <div className="flex items-start gap-2 rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                <span>{heatmaps.anatomy.view_warning}</span>
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] text-slate-600">
              <span className="inline-flex items-center gap-1.5">
                <MapPin className="h-3.5 w-3.5 text-rose-500" />
                Anatomy-masked Grad-CAM inside segmented lungs &amp; heart
                {heatmaps?.anatomy?.cardiothoracic_ratio != null && (
                  <strong className="ml-1 rounded bg-white px-1.5 py-0.5 font-mono text-[10.5px] text-[#065e2e] ring-1 ring-[#c7d6cd]">
                    CTR {heatmaps.anatomy.cardiothoracic_ratio.toFixed(2)} ({heatmaps.anatomy.ctr_status})
                  </strong>
                )}
              </span>
              <span className="text-[10px] text-slate-500">Draft aid · Verify clinically</span>
            </div>
          </div>
        </div>

        {/* RIGHT: Fixed 4-Tab Bar + Independently Scrollable Output Pane */}
        <div className="flex min-h-0 flex-col gap-3 xl:col-span-6 xl:h-full xl:overflow-hidden">
          <div className="grid shrink-0 grid-cols-2 gap-1 rounded-xl border border-[#c7d6cd] bg-white p-1 shadow-[0_4px_14px_rgba(6,55,28,0.05)] sm:grid-cols-4">
            {(
              [
                ['findings', 'Findings', Sparkles],
                ['concepts', 'Concepts', BrainCircuit],
                ['compare', `Report${conflicts > 0 ? ` (${conflicts})` : ''}`, GitCompare],
                ['signoff', 'Sign-Off', ShieldCheck],
              ] as const
            ).map(([key, label, Icon]) => {
              const active = tab === key
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => goToTab(key)}
                  className={`flex items-center justify-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-semibold transition ${
                    active
                      ? 'bg-[#065e2e] text-white shadow-sm'
                      : 'text-slate-600 hover:bg-emerald-50/70 hover:text-[#065e2e]'
                  }`}
                >
                  <Icon className={`h-3.5 w-3.5 shrink-0 ${active ? 'text-[#7df04a]' : 'text-slate-400'}`} />
                  <span className="truncate">{label}</span>
                </button>
              )
            })}
          </div>

          <div className="min-h-0 flex-1 space-y-4 pb-4 xl:overflow-y-auto xl:pr-2">
          {/* ===== TAB 2: SIDE-BY-SIDE CONCEPTS (compact Healthy vs Patient card RIGHT ON TOP inside right pane!) ===== */}
          {tab === 'concepts' && (
            <div className="space-y-3">
              {/* Compact Healthy vs Patient Comparison Card at TOP of right pane */}
              <div className="overflow-hidden rounded-2xl border border-[#065e2e]/35 bg-white shadow-sm">
                <div className="flex items-center justify-between gap-2 border-b border-emerald-100 bg-emerald-50/90 px-4 py-2">
                  <div className="min-w-0">
                    <p className="text-[9.5px] font-bold tracking-wider text-[#065e2e] uppercase">
                      {activeConceptLocate
                        ? `True Per-Concept Occlusion Map · ${formatConditionLabel(activeConceptLocate.matched_condition)}`
                        : 'Healthy vs. Patient Comparison'}
                    </p>
                    <p className="truncate text-xs font-bold text-slate-900 first-letter:uppercase">
                      {locatingConcept
                        ? `Loading: ${locatingConcept}…`
                        : activeConceptLocate?.concept_text || 'Click any concept below'}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => goToTab('healthy')}
                    className="shrink-0 rounded-lg bg-[#065e2e] px-2.5 py-1 text-[10.5px] font-semibold text-white hover:bg-[#087439]"
                  >
                    Full View
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-3 p-3">
                  <div className="space-y-1">
                    <div className="flex justify-center rounded-xl border border-emerald-200 bg-black p-1">
                      <div className="relative aspect-square w-full max-w-[136px] overflow-hidden rounded-lg sm:h-32 sm:w-auto">
                        {healthyRef?.image_url && (
                          <img src={healthyRef.image_url} alt="Healthy Reference" className="block h-full w-full object-fill" />
                        )}
                        {healthyRef?.contour_url && (
                          <img src={healthyRef.contour_url} alt="Healthy contours" className="pointer-events-none absolute inset-0 h-full w-full opacity-75" />
                        )}
                        {activeConceptLocate?.pin && (
                          <span
                            style={{ left: `${activeConceptLocate.pin.x_pct}%`, top: `${activeConceptLocate.pin.y_pct}%` }}
                            className="pointer-events-none absolute h-10 w-10 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-dashed border-emerald-400 transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]"
                          />
                        )}
                        <span className="absolute top-1 left-1 rounded bg-emerald-700/90 px-1.5 py-0.5 text-[9px] font-bold text-white">HEALTHY</span>
                      </div>
                    </div>
                    <p className="text-center font-mono text-[10.5px] font-semibold text-emerald-700">
                      Ref: {activeConceptLocate?.healthy_score != null ? `${(activeConceptLocate.healthy_score * 100).toFixed(1)}%` : '—'}
                      {activeConceptLocate?.healthy_ctr != null ? ` · CTR ${activeConceptLocate.healthy_ctr.toFixed(2)}` : ''}
                    </p>
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-center rounded-xl border border-rose-200 bg-black p-1">
                      <div className="relative aspect-square w-full max-w-[136px] overflow-hidden rounded-lg sm:h-32 sm:w-auto">
                        {exam.xray_url && (
                          <img src={exam.xray_url} alt="Patient Scan" className="block h-full w-full object-fill" />
                        )}
                        {activeConceptLocate?.overlay_url && (
                          <img
                            key={activeConceptLocate.overlay_url}
                            src={activeConceptLocate.overlay_url}
                            alt="Grad-CAM heatmap"
                            style={{ '--hm-opacity': 0.75 } as React.CSSProperties}
                            className="anim-xray-swap pointer-events-none absolute inset-0 h-full w-full"
                          />
                        )}
                        {activeConceptLocate?.pin && (
                          <span
                            style={{ left: `${activeConceptLocate.pin.x_pct}%`, top: `${activeConceptLocate.pin.y_pct}%` }}
                            className="pointer-events-none absolute h-10 w-10 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-dashed border-rose-400 transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]"
                          />
                        )}
                        <span className="absolute top-1 left-1 rounded bg-rose-600/90 px-1.5 py-0.5 text-[9px] font-bold text-white">PATIENT</span>
                      </div>
                    </div>
                    <p className="text-center font-mono text-[10.5px] font-semibold text-rose-600">
                      {activeConceptLocate?.patient_score != null ? `${(activeConceptLocate.patient_score * 100).toFixed(1)}%` : '—'}
                      {activeConceptLocate?.diff_pct != null ? ` (${activeConceptLocate.diff_pct >= 0 ? '+' : ''}${activeConceptLocate.diff_pct.toFixed(1)}%)` : ''}
                      {activeConceptLocate?.patient_ctr != null ? ` · CTR ${activeConceptLocate.patient_ctr.toFixed(2)}` : ''}
                    </p>
                  </div>
                </div>

                {activeConceptLocate && (
                  <p className="border-t border-slate-100 bg-[#f6faf7] px-3.5 py-2 text-[11px] leading-snug text-slate-700">
                    {activeConceptLocate.visual_difference || activeConceptLocate.note}
                  </p>
                )}
              </div>

              {/* Compact Sub-View Switcher + Condition Pills + Clickable Concept Rows */}
              <div className="space-y-2 rounded-2xl border border-[#c7d6cd] bg-white p-3.5 shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="inline-flex rounded-lg bg-[#eef4f0] p-0.5 text-[11px]">
                    <button
                      type="button"
                      onClick={() => setConceptView('condition')}
                      className={`rounded-md px-2.5 py-1 font-semibold transition ${conceptView === 'condition' ? 'bg-[#065e2e] text-white shadow-sm' : 'text-slate-600 hover:text-[#065e2e]'}`}
                    >
                      By Condition
                    </button>
                    <button
                      type="button"
                      onClick={() => setConceptView('bank')}
                      className={`rounded-md px-2.5 py-1 font-semibold transition ${conceptView === 'bank' ? 'bg-[#065e2e] text-white shadow-sm' : 'text-slate-600 hover:text-[#065e2e]'}`}
                    >
                      Top 12 Matched
                    </button>
                  </div>
                  <span className="text-[10.5px] text-slate-400">Updates top images &amp; left X-ray</span>
                </div>

                {conceptView === 'condition' && (
                  <div className="flex flex-wrap gap-1.5">
                    {displayFindings.map((f) => {
                      const active = selectedCond === f.condition
                      return (
                        <button
                          key={f.condition}
                          type="button"
                          onClick={() => {
                            setSelectedCond(f.condition)
                            setHeatmapVisible(true)
                            // Directly compute & show this condition's own fresh occlusion map (never snap back!)
                            const firstSupport =
                              (exam?.image_analysis?.per_prediction_concept_contributions?.[f.condition] || []).find(
                                (c) => c.direction === 'supports'
                              )?.concept || ''
                            if (firstSupport) {
                              handleLocateConcept(firstSupport, f.condition, false, true)
                            } else {
                              setActiveConceptLocate(null)
                            }
                          }}
                          className={`rounded-full px-2.5 py-1 text-[11px] font-semibold transition ${active ? 'bg-[#065e2e] text-white shadow-sm' : 'border border-slate-200 bg-slate-50 text-slate-700 hover:border-emerald-300'}`}
                        >
                          {formatConditionLabel(f.condition)}
                          {heatmaps?.probabilities?.[f.condition] != null ? ` · ${(heatmaps.probabilities[f.condition] * 100).toFixed(0)}%` : ''}
                        </button>
                      )
                    })}
                  </div>
                )}

                <div className="space-y-1.5 pt-1">
                  {conceptView === 'condition' ? (
                    <>
                      {supportingConcepts.map((c) => {
                        const isLoc = activeConceptLocate?.concept_text === c.concept
                        return (
                          <button
                            key={c.concept_idx}
                            type="button"
                            onClick={() => handleLocateConcept(c.concept, selectedCond, false, true)}
                            className={`flex w-full items-center justify-between gap-2 rounded-xl px-3 py-2 text-left text-xs transition ${isLoc ? 'bg-emerald-100 ring-2 ring-[#065e2e]' : 'bg-[#f4faf6] ring-1 ring-emerald-200/70 hover:bg-emerald-50'}`}
                          >
                            <span className="flex min-w-0 items-center gap-1.5 font-medium text-slate-800 first-letter:uppercase">
                              <MapPin className={`h-3 w-3 shrink-0 ${isLoc ? 'text-rose-500' : 'text-[#0b7a3d]'}`} />
                              <span className="truncate">{c.concept}</span>
                            </span>
                            <span className="shrink-0 font-mono text-[10px] font-bold text-[#065e2e] tabular-nums">
                              {isLoc ? 'Shown' : `+${c.contribution_score.toFixed(3)}`}
                            </span>
                          </button>
                        )
                      })}
                      {opposingConcepts.map((c) => {
                        const isLoc = activeConceptLocate?.concept_text === c.concept
                        return (
                          <button
                            key={c.concept_idx}
                            type="button"
                            onClick={() => handleLocateConcept(c.concept, selectedCond, false, true)}
                            className={`flex w-full items-center justify-between gap-2 rounded-xl px-3 py-2 text-left text-xs transition ${isLoc ? 'bg-rose-100 ring-2 ring-rose-500' : 'bg-rose-50/70 ring-1 ring-rose-200/70 hover:bg-rose-50'}`}
                          >
                            <span className="flex min-w-0 items-center gap-1.5 font-medium text-slate-800 first-letter:uppercase">
                              <ThumbsDown className="h-3 w-3 shrink-0 text-rose-500" />
                              <span className="truncate">{c.concept}</span>
                            </span>
                            <span className="shrink-0 font-mono text-[10px] font-bold text-rose-700 tabular-nums">
                              {c.contribution_score.toFixed(3)}
                            </span>
                          </button>
                        )
                      })}
                    </>
                  ) : (
                    topBankConcepts.slice(0, 12).map((c) => {
                      const isLoc = activeConceptLocate?.concept_text === c.concept
                      return (
                        <button
                          key={c.concept_idx}
                          type="button"
                          onClick={() => handleLocateConcept(c.concept, selectedCond)}
                          className={`flex w-full items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left text-xs transition ${isLoc ? 'border-[#065e2e] bg-emerald-100 ring-1 ring-[#065e2e]' : 'border-slate-100 bg-slate-50 hover:border-emerald-300 hover:bg-emerald-50/50'}`}
                        >
                          <span className="flex min-w-0 items-center gap-1.5 text-slate-800">
                            <MapPin className={`h-3 w-3 shrink-0 ${isLoc ? 'text-rose-500' : 'text-emerald-600'}`} />
                            <span className="font-mono text-[10px] font-bold text-slate-400">#{c.rank}</span>
                            <span className="truncate first-letter:uppercase">{c.concept}</span>
                          </span>
                          <span className="shrink-0 font-mono text-[10px] font-bold text-[#065e2e] tabular-nums">
                            {isLoc ? 'Shown' : c.similarity.toFixed(3)}
                          </span>
                        </button>
                      )
                    })
                  )}
                </div>
              </div>
            </div>
          )}

          {/* ===== TAB 1: RANKED FINDINGS & INLINE CONCEPTS ===== */}
          {tab === 'findings' && (
            <div className="space-y-4">
              {/* Verdict Overview Strip */}
              <div className="grid grid-cols-3 gap-3">
                <div className="rounded-2xl border border-[#c7d6cd] bg-white p-4 shadow-sm">
                  <p className="text-[10px] font-bold tracking-wider text-slate-400 uppercase">
                    Flagged
                  </p>
                  <p className={`mt-1 text-2xl font-extrabold tabular-nums ${posCount > 0 ? 'text-rose-600' : 'text-[#065e2e]'}`}>
                    {posCount}
                  </p>
                  <p className="text-[11px] text-slate-500">Above alert threshold</p>
                </div>
                <div className="rounded-2xl border border-[#c7d6cd] bg-white p-4 shadow-sm">
                  <p className="text-[10px] font-bold tracking-wider text-slate-400 uppercase">
                    Top Condition
                  </p>
                  <p className="mt-1 truncate text-sm font-bold text-slate-900">
                    {topFinding ? formatConditionLabel(topFinding.condition) : 'None'}
                  </p>
                  <p className="font-mono text-xs font-semibold text-[#065e2e] tabular-nums">
                    {topFinding ? `${(topFinding.probability * 100).toFixed(0)}% score` : '—'}
                  </p>
                </div>
                <div className="rounded-2xl border border-[#c7d6cd] bg-white p-4 shadow-sm">
                  <p className="text-[10px] font-bold tracking-wider text-slate-400 uppercase">
                    Concept Bank
                  </p>
                  <p className="mt-1 text-2xl font-extrabold text-[#065e2e] tabular-nums">
                    {topBankConcepts.length}
                  </p>
                  <p className="text-[11px] text-slate-500">
                    Top matched / {(imgAI.concept_bank_size / 1000).toFixed(0)}K
                  </p>
                </div>
              </div>

              {/* Automatic Open-Vocabulary Disease Screening (image-only, zero manual search!) */}
              {openVocab && (
                <div className="rounded-2xl border border-[#c7d6cd] bg-white p-4 shadow-sm space-y-2.5">
                  <div>
                    <h4 className="text-xs font-bold text-slate-900">
                      Automatic Extra-Disease Screening (Beyond 14 Classes)
                    </h4>
                    <p className="text-[11px] text-slate-500">
                      Zero-shot predictions from the X-ray pixels — click any detected disease to locate it.
                    </p>
                  </div>

                  {(() => {
                    const notable = openVocab.diseases.filter(
                      (d) => d.status === 'Strong signal' || d.status === 'Possible clue'
                    )
                    if (notable.length === 0) {
                      return (
                        <p className="rounded-xl bg-[#f4f8f5] px-3 py-2 text-xs text-slate-500">
                          No strong extra-class pattern detected above the healthy reference baseline.
                        </p>
                      )
                    }
                    return (
                      <div className="flex flex-wrap gap-1.5">
                        {notable.map((d) => {
                          const strong = d.status === 'Strong signal'
                          return (
                            <button
                              key={d.disease}
                              type="button"
                              onClick={() => handleLocateConcept(d.disease, d.disease, true)}
                              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-[11.5px] font-semibold transition ${
                                strong
                                  ? 'bg-rose-50 text-rose-800 ring-1 ring-rose-300 hover:bg-rose-100'
                                  : 'bg-amber-50 text-amber-800 ring-1 ring-amber-300 hover:bg-amber-100'
                              }`}
                              title={
                                d.delta_vs_healthy != null
                                  ? `Similarity ${d.similarity.toFixed(3)} vs healthy ${d.healthy_similarity?.toFixed(3)} (${d.delta_vs_healthy >= 0 ? '+' : ''}${d.delta_vs_healthy.toFixed(3)}) — click to locate`
                                  : `Similarity ${d.similarity.toFixed(3)} — click to locate`
                              }
                            >
                              <MapPin className="h-3.5 w-3.5 shrink-0" />
                              <span>{d.disease}</span>
                              <span className="font-mono text-[10px] opacity-80">
                                {d.similarity.toFixed(2)}
                              </span>
                            </button>
                          )
                        })}
                      </div>
                    )
                  })()}
                </div>
              )}

              {/* Honest Zero-Shot Concept Pattern Alert (e.g. Pulmonary TB — outside 14 trained labels) */}
              {zeroShotTbAlert && (
                <div className="rounded-2xl border border-amber-300 bg-amber-50/90 p-4 shadow-sm">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
                      <h4 className="text-sm font-bold text-amber-950">{zeroShotTbAlert.title}</h4>
                    </div>
                    <span className="rounded-full bg-amber-200/80 px-2.5 py-0.5 text-[10px] font-bold text-amber-900 uppercase">
                      Zero-Shot Concept Match
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-amber-900">
                    Tuberculosis is outside the 14 trained classifier labels, so it was mapped to closer classes above
                    (such as Consolidation / Lung Lesion / Pneumonia). However, this X-ray’s top retrieved concepts match
                    a classic TB-like upper-lobe cavitary/nodular pattern:
                  </p>
                  <div className="mt-2.5 space-y-1.5">
                    {zeroShotTbAlert.evidence.map((ev) => (
                      <button
                        key={ev.concept_idx}
                        type="button"
                        onClick={() => handleLocateConcept(ev.concept, selectedCond)}
                        className="flex w-full items-center justify-between gap-2 rounded-lg bg-white/90 px-3 py-1.5 text-left text-xs ring-1 ring-amber-200 transition hover:bg-white hover:ring-amber-400"
                      >
                        <span className="truncate text-slate-800 first-letter:uppercase">{ev.concept}</span>
                        <span className="shrink-0 font-mono text-[10px] font-bold text-amber-800 tabular-nums">
                          sim {ev.similarity.toFixed(3)}
                        </span>
                      </button>
                    ))}
                  </div>
                  <p className="mt-2 text-[10.5px] text-amber-800">
                    Differential also includes cavitary pneumonia, fungal infection, or lung mass — confirm clinically
                    with sputum AFB / GeneXpert and radiologist review.
                  </p>
                </div>
              )}

              {/* Section Header */}
              <div className="flex items-center justify-between px-1">
                <div>
                  <h3 className="text-sm font-bold text-slate-900">
                    Ranked Differential Findings
                  </h3>
                  <p className="text-[11px] text-slate-500">
                    Showing flagged conditions plus top runner-ups so you can compare across diseases.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => goToTab('concepts')}
                  className="inline-flex items-center gap-1 text-xs font-semibold text-[#065e2e] hover:underline"
                >
                  All Concepts <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>

              {/* Multi-Disease Finding Cards */}
              <div className="space-y-3">
                {displayFindings.map((f, idx) => {
                  const pinNum = idx + 1
                  const active = selectedCond === f.condition
                  const hasPin = xrayPins.some((p) => p.label === f.condition)
                  const match = getReportMatchBadge(f.condition)
                  const region =
                    heatmaps?.hotspots?.[f.condition]?.[0]?.region ||
                    heatmaps?.peak_regions?.[f.condition]
                  const reasons = (imgAI.per_prediction_concept_contributions[f.condition] || [])
                    .filter((c) => c.direction === 'supports')
                    .slice(0, 3)

                  const badgeCls = f.predicted_positive
                    ? f.is_primary_supported
                      ? 'bg-rose-500 text-white'
                      : 'bg-amber-400 text-slate-950'
                    : 'bg-emerald-100 text-[#065e2e]'

                  const pct = Math.min(100, Math.max(0, f.probability * 100))
                  const thrPct = Math.min(100, Math.max(0, f.threshold * 100))

                  return (
                    <div
                      key={f.condition}
                      onClick={() => {
                        setSelectedCond(f.condition)
                        setHeatmapVisible(true)
                        setPinsVisible(true)
                      }}
                      className={`cursor-pointer rounded-2xl border bg-white p-4.5 transition ${
                        active
                          ? 'border-[#065e2e] shadow-md ring-1 ring-[#065e2e]/20'
                          : 'border-[#c7d6cd] hover:border-[#0b7a3d]/60'
                      }`}
                    >
                      {/* Top row */}
                      <div className="flex items-start justify-between gap-3">
                        <div className="flex items-start gap-3">
                          <span
                            className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-xs font-extrabold ${badgeCls}`}
                            title={hasPin ? `Pinned on X-ray as #${pinNum}` : 'Ranked finding'}
                          >
                            {pinNum}
                          </span>
                          <div>
                            <div className="flex flex-wrap items-center gap-1.5">
                              <h4 className="text-[15px] font-bold text-slate-900">{formatConditionLabel(f.condition)}</h4>
                              {f.predicted_positive ? (
                                <span className="rounded-full bg-rose-50 px-2 py-0.5 text-[10px] font-bold text-rose-700 ring-1 ring-rose-200">
                                  Flagged
                                </span>
                              ) : (
                                <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-600">
                                  Below threshold
                                </span>
                              )}
                              {!f.is_primary_supported && (
                                <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                                  Low-n
                                </span>
                              )}
                              {match && (
                                <span
                                  className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ${match.cls}`}
                                >
                                  {match.text}
                                </span>
                              )}
                            </div>
                            {region && (
                              <p className="mt-0.5 flex items-center gap-1 text-[11.5px] text-slate-500">
                                <MapPin className="h-3 w-3 text-slate-400" />
                                Focus zone: <strong className="text-slate-700">{region}</strong>
                                {!f.is_primary_supported && (
                                  <span className="text-[10px] text-amber-700">(approx. · low-n)</span>
                                )}
                              </p>
                            )}
                          </div>
                        </div>

                        <div className="text-right">
                          <p
                            className={`font-mono text-2xl font-bold tabular-nums ${
                              f.predicted_positive ? 'text-rose-600' : 'text-[#065e2e]'
                            }`}
                          >
                            {pct.toFixed(0)}%
                          </p>
                          <p className="font-mono text-[10px] text-slate-400">
                            thr {thrPct.toFixed(0)}%
                          </p>
                          {heatmaps?.probabilities?.[f.condition] != null && (
                            <p
                              className="mt-0.5 font-mono text-[10px] font-semibold text-[#065e2e]"
                              title="Cross-check score from 7-hospital DenseNet-121 model"
                            >
                              7-hosp {(heatmaps.probabilities[f.condition] * 100).toFixed(0)}%
                            </p>
                          )}
                        </div>
                      </div>

                      {/* Probability Bar with Threshold Tick */}
                      <div className="relative mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-100">
                        <div
                          className={`h-full rounded-full transition-all ${
                            f.predicted_positive ? 'bg-rose-500' : 'bg-[#0b7a3d]/75'
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                        <div
                          className="absolute inset-y-0 w-[2px] bg-slate-800"
                          style={{ left: `${thrPct}%` }}
                          title={`Decision threshold: ${thrPct.toFixed(0)}%`}
                        />
                      </div>

                      {/* Inline Top Supporting Clinical Concepts with REAL numeric scores */}
                      {reasons.length > 0 && (
                        <div className="mt-3.5 border-t border-slate-100 pt-3">
                          <div className="mb-1.5 flex items-center justify-between">
                            <p className="text-[10px] font-bold tracking-wider text-slate-400 uppercase">
                              Top Supporting Clinical Concepts
                            </p>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation()
                                setSelectedCond(f.condition)
                                goToTab('concepts')
                              }}
                              className="text-[10.5px] font-semibold text-[#065e2e] hover:underline"
                            >
                              Inspect all →
                            </button>
                          </div>
                          <ul className="space-y-1.5">
                            {reasons.map((r) => {
                              const isLoc = activeConceptLocate?.concept_text === r.concept
                              return (
                                <li key={r.concept_idx}>
                                  <button
                                    type="button"
                                    onClick={(e) => {
                                      e.stopPropagation()
                                      handleLocateConcept(r.concept, f.condition)
                                    }}
                                    className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs transition ${
                                      isLoc
                                        ? 'bg-emerald-100 ring-1 ring-[#065e2e]'
                                        : 'bg-[#f4f8f5] hover:bg-emerald-50 hover:ring-1 hover:ring-emerald-300'
                                    }`}
                                    title="Click to point to this concept's location on the X-ray"
                                  >
                                    <span className="flex min-w-0 items-center gap-1.5 truncate text-slate-700 first-letter:uppercase">
                                      <MapPin className={`h-3 w-3 shrink-0 ${isLoc ? 'text-rose-500' : 'text-emerald-600'}`} />
                                      <span className="truncate">{r.concept}</span>
                                    </span>
                                    <span className="shrink-0 rounded bg-white px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#065e2e] ring-1 ring-emerald-200/80 tabular-nums">
                                      sim {r.image_similarity.toFixed(2)}
                                    </span>
                                  </button>
                                </li>
                              )
                            })}
                          </ul>
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>

              {/* All 14 Conditions Ranked Score Bars */}
              <div className="rounded-2xl border border-[#c7d6cd] bg-white shadow-sm">
                <button
                  type="button"
                  onClick={() => setShowAll14((v) => !v)}
                  className="flex w-full items-center justify-between px-5 py-3.5 text-xs font-bold text-slate-700 hover:text-[#065e2e]"
                >
                  <span>All 14 Conditions — Full Probability Breakdown</span>
                  {showAll14 ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                </button>
                {showAll14 && (
                  <div className="space-y-2 border-t border-slate-100 px-5 py-4">
                    {allSortedFindings.map((f) => {
                      const pct = Math.min(100, Math.max(0, f.probability * 100))
                      const thrPct = Math.min(100, Math.max(0, f.threshold * 100))
                      return (
                        <button
                          key={f.condition}
                          type="button"
                          onClick={() => {
                            setSelectedCond(f.condition)
                            setHeatmapVisible(true)
                          }}
                          className={`block w-full rounded-lg px-2.5 py-2 text-left transition ${
                            selectedCond === f.condition
                              ? 'bg-emerald-50 ring-1 ring-emerald-200'
                              : 'hover:bg-slate-50'
                          }`}
                        >
                          <div className="flex items-center justify-between text-xs">
                            <span className="flex items-center gap-2 font-semibold text-slate-800">
                              {formatConditionLabel(f.condition)}
                              {!f.is_primary_supported && (
                                <span className="text-[10px] font-medium text-amber-700">(low-n)</span>
                              )}
                              {f.predicted_positive && (
                                <span className="rounded bg-rose-100 px-1.5 py-0.5 text-[9px] font-bold text-rose-700 uppercase">
                                  Pos
                                </span>
                              )}
                            </span>
                            <span className="font-mono text-[11px] text-slate-600 tabular-nums">
                              <strong className={f.predicted_positive ? 'text-rose-600' : 'text-slate-800'}>
                                {pct.toFixed(1)}%
                              </strong>{' '}
                              <span className="text-slate-400">/ thr {thrPct.toFixed(0)}%</span>
                            </span>
                          </div>
                          <div className="relative mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                            <div
                              className={`h-full rounded-full ${
                                f.predicted_positive ? 'bg-rose-500' : 'bg-[#0b7a3d]/65'
                              }`}
                              style={{ width: `${pct}%` }}
                            />
                            <div
                              className="absolute inset-y-0 w-[2px] bg-slate-700"
                              style={{ left: `${thrPct}%` }}
                            />
                          </div>
                        </button>
                      )
                    })}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ===== TAB 3: NEAT REPORT COMPARISON ===== */}
          {tab === 'compare' && (
            <div className="space-y-4">
              {!rptAI?.cleaned_report ? (
                <div className="rounded-2xl border border-dashed border-[#b8c9be] bg-white p-10 text-center text-xs text-slate-500">
                  No radiology report was attached for this examination.
                </div>
              ) : (
                <>
                  <div className="rounded-2xl border border-[#c7d6cd] bg-white p-5 shadow-sm">
                    <div className="mb-3 flex items-center gap-2">
                      <FileText className="h-4 w-4 text-blue-600" />
                      <h3 className="text-sm font-bold text-slate-900">
                        Uploaded Report {exam.report_filename ? `(${exam.report_filename})` : ''}
                      </h3>
                    </div>
                    <p className="whitespace-pre-wrap rounded-xl bg-slate-50 p-3.5 font-mono text-xs leading-relaxed text-slate-700">
                      {rptAI.cleaned_report}
                    </p>
                  </div>

                  <div className="overflow-hidden rounded-2xl border border-[#c7d6cd] bg-white shadow-sm">
                    <div className="border-b border-slate-100 px-5 py-3.5">
                      <h3 className="text-sm font-bold text-slate-900">
                        Side-by-Side Findings Audit
                      </h3>
                      <p className="text-[11px] text-slate-500">
                        Image model and report NLP ran completely separately before comparing.
                      </p>
                    </div>
                    {compareRows.length === 0 ? (
                      <p className="p-6 text-center text-xs text-slate-500">
                        Both the X-ray AI and report agree: no major discrepancies found.
                      </p>
                    ) : (
                      <div className="divide-y divide-slate-100">
                        {compareRows.map((item) => {
                          const isConflict = Boolean(item.review_reason)
                          const isBoth =
                            item.image_predicted === 'positive' && item.report_status === 'positive'
                          return (
                            <div
                              key={item.condition}
                              onClick={() => {
                                setSelectedCond(item.condition)
                                setHeatmapVisible(true)
                              }}
                              className="cursor-pointer px-5 py-3.5 transition hover:bg-emerald-50/40"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="text-sm font-bold text-slate-900">
                                  {formatConditionLabel(item.condition)}
                                </span>
                                <span
                                  className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold uppercase ${
                                    isConflict
                                      ? 'bg-rose-50 text-rose-700 ring-1 ring-rose-200'
                                      : isBoth
                                        ? 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200'
                                        : 'bg-amber-50 text-amber-800 ring-1 ring-amber-200'
                                  }`}
                                >
                                  {isConflict ? 'Mismatch' : isBoth ? 'Agreed' : 'Image Only'}
                                </span>
                              </div>
                              <p className="mt-1 text-xs text-slate-600">
                                AI X-ray:{' '}
                                <strong>
                                  {(item.image_probability * 100).toFixed(0)}% ({item.image_predicted})
                                </strong>
                                {' · '}
                                Report:{' '}
                                <strong className="capitalize">
                                  {item.report_status.replace('_', ' ')}
                                </strong>
                              </p>
                              {item.report_evidence.length > 0 && (
                                <p className="mt-1.5 text-[11px] text-slate-500 italic">
                                  “{item.report_evidence[0].clause}”
                                </p>
                              )}
                            </div>
                          )
                        })}
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>
          )}

          {/* ===== TAB 4: SIGN-OFF & OPTIONAL RESEARCH ABLATION ===== */}
          {tab === 'signoff' && (
            <div className="space-y-4">
              <div className="rounded-2xl border border-[#c7d6cd] bg-white p-6 shadow-sm">
                <h3 className="text-sm font-bold text-slate-900">Radiologist Sign-Off</h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  Saved directly into the downloadable draft PDF report.
                </p>

                {reviewSavedMsg && (
                  <div className="mt-3 rounded-lg bg-emerald-50 px-3 py-2 text-xs font-medium text-emerald-800 ring-1 ring-emerald-200">
                    {reviewSavedMsg}
                  </div>
                )}

                <div className="mt-4 grid grid-cols-2 gap-2">
                  {(
                    [
                      ['approved', 'Approved Draft'],
                      ['needs_followup', 'Needs Follow-Up'],
                      ['flagged_discrepancy', 'Flag Mismatch'],
                      ['pending_review', 'Pending Review'],
                    ] as const
                  ).map(([val, label]) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => setReviewStatus(val)}
                      className={`rounded-xl border px-3 py-2 text-xs font-semibold transition ${
                        reviewStatus === val
                          ? 'border-[#065e2e] bg-[#065e2e] text-white'
                          : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <textarea
                  rows={4}
                  value={reviewNotes}
                  onChange={(e) => setReviewNotes(e.target.value)}
                  placeholder="Add clinical verification notes or addendum…"
                  className="mt-4 w-full rounded-xl border border-slate-300 p-3 text-xs outline-none focus:border-[#0b7a3d] focus:ring-2 focus:ring-emerald-500/20"
                />

                <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[11px] text-slate-400">
                    {exam.reviewed_by ? `Signed by ${exam.reviewed_by}` : 'Awaiting sign-off'}
                  </span>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      disabled={savingReview}
                      onClick={handleSaveReview}
                      className="rounded-xl bg-[#065e2e] px-4 py-2 text-xs font-semibold text-white hover:bg-[#087439] disabled:opacity-50"
                    >
                      {savingReview ? 'Saving…' : 'Save Decision'}
                    </button>
                    <button
                      type="button"
                      onClick={() => api.downloadPdf(exam.exam_uid)}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-[#065e2e] bg-emerald-50 px-4 py-2 text-xs font-semibold text-[#065e2e] hover:bg-emerald-100"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Export PDF
                    </button>
                  </div>
                </div>
              </div>

              {/* Collapsed Research Concept Ablation */}
              <div className="rounded-2xl border border-[#c7d6cd] bg-white">
                <button
                  type="button"
                  onClick={() => setShowAblation((v) => !v)}
                  className="flex w-full items-center justify-between px-5 py-3.5 text-xs font-semibold text-slate-700"
                >
                  <span className="inline-flex items-center gap-2">
                    <FlaskConical className="h-4 w-4 text-amber-500" />
                    What-If Concept Ablation (Research Audit Tool)
                  </span>
                  {showAblation ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                </button>
                {showAblation && (
                  <div className="space-y-3 border-t border-slate-100 p-5">
                    <p className="text-[11px] text-slate-500">
                      Select concepts to temporarily remove from the image embedding (simplified
                      inference-time ablation; does not refit weights).
                    </p>
                    <div className="max-h-56 space-y-1.5 overflow-y-auto pr-1">
                      {imgAI.top_retrieved_concepts.slice(0, 10).map((c) => {
                        const checked = checkedConcepts.includes(c.concept_idx)
                        return (
                          <label
                            key={c.concept_idx}
                            className="flex cursor-pointer items-center gap-2.5 rounded-lg bg-slate-50 px-3 py-2 text-xs"
                          >
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() =>
                                setCheckedConcepts((prev) =>
                                  prev.includes(c.concept_idx)
                                    ? prev.filter((x) => x !== c.concept_idx)
                                    : [...prev, c.concept_idx]
                                )
                              }
                              className="h-3.5 w-3.5 accent-amber-500"
                            />
                            <span className="flex-1 text-slate-700">{c.concept}</span>
                            <span className="font-mono text-[10px] text-[#065e2e]">
                              +{c.similarity.toFixed(2)}
                            </span>
                          </label>
                        )
                      })}
                    </div>
                    <button
                      type="button"
                      disabled={checkedConcepts.length === 0 || ablating}
                      onClick={handleRunAblation}
                      className="rounded-lg bg-amber-500 px-3.5 py-2 text-xs font-bold text-slate-950 hover:bg-amber-400 disabled:opacity-40"
                    >
                      {ablating ? 'Running…' : `Run Ablation (${checkedConcepts.length})`}
                    </button>
                    {ablation && (
                      <div className="rounded-lg bg-amber-50 p-3 text-[11px] text-amber-900 ring-1 ring-amber-200">
                        <div className="flex flex-wrap gap-2 font-mono font-semibold">
                          {Object.entries(ablation.deltas)
                            .filter(([, d]) => Math.abs(d) >= 0.005)
                            .slice(0, 5)
                            .map(([lbl, d]) => (
                              <span key={lbl}>
                                {lbl}: {d > 0 ? '+' : ''}
                                {(d * 100).toFixed(1)}%
                              </span>
                            ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
          </div>
        </div>
      </div>
      )}
    </div>
  )
}
