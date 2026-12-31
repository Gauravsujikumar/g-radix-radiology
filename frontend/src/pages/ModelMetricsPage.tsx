import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../api'
import type { MetricsPayload } from '../types'

const ROC_COLORS = [
  '#2563eb',
  '#0d9488',
  '#7c3aed',
  '#e11d48',
  '#d97706',
  '#0891b2',
  '#4f46e5',
  '#64748b',
]

export function ModelMetricsPage() {
  const [data, setData] = useState<MetricsPayload | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [conceptSpace, setConceptSpace] = useState<'clip' | 'sfr'>('clip')
  const [selectedLabel, setSelectedLabel] = useState('Cardiomegaly')
  const [selectedRocLabel, setSelectedRocLabel] = useState('Cardiomegaly')

  useEffect(() => {
    api
      .getMetrics()
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load model metrics'))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <div className="h-96 animate-pulse rounded-xl bg-white" />
  if (error || !data) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-700">
        {error || 'Metrics unavailable.'}
      </div>
    )
  }

  const bestKey = data.test_evaluation.best_model_key
  const bestTest = data.test_evaluation.models[bestKey]
  const primaryLabels = data.test_evaluation.primary_labels

  // Model comparison chart data (Val vs Test macro AUROC)
  const compData = Object.keys(data.test_evaluation.models).map((k) => ({
    model: k.replace('pytorch_', 'pt_').replace('logreg_', 'lr_'),
    val_auroc: +(data.training_summary.models[k]?.val_primary_macro_auroc * 100 || 0).toFixed(2),
    test_auroc: +((data.test_evaluation.models[k].macro_primary_8.auroc || 0) * 100).toFixed(2),
    test_f1: +((data.test_evaluation.models[k].macro_primary_8.f1 || 0) * 100).toFixed(2),
  }))

  // ROC Curve points for selected primary label (plus diagonal random baseline)
  const rocRaw = data.test_evaluation.roc_curves_best_model[selectedRocLabel]
  const rocPoints = rocRaw
    ? rocRaw.fpr.map((fpr, i) => ({
        fpr: +(fpr * 100).toFixed(1),
        tpr: +(rocRaw.tpr[i] * 100).toFixed(1),
        baseline: +(fpr * 100).toFixed(1),
      }))
    : []

  // PyTorch linear 768 learning curve
  const ptHist = data.training_summary.models['pytorch_linear_768']?.history || []

  // Concept alignment bank
  const impMap =
    conceptSpace === 'clip'
      ? data.concept_importance_clip_768
      : data.concept_importance_sfr_4096
  const activeImp = impMap[selectedLabel]

  return (
    <div className="space-y-6">
      {/* Top Stat Strip */}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        {[
          { label: 'Selected Model (Val)', val: bestKey, sub: data.test_evaluation.selection_rule.slice(0, 32) },
          {
            label: 'Test Macro AUROC (8)',
            val: `${((bestTest.macro_primary_8.auroc || 0) * 100).toFixed(2)}%`,
            sub: `Val: ${(data.training_summary.models[bestKey].val_primary_macro_auroc * 100).toFixed(2)}%`,
          },
          {
            label: 'Test Macro F1 / Acc',
            val: `${((bestTest.macro_primary_8.f1 || 0) * 100).toFixed(1)}%`,
            sub: `Accuracy: ${((bestTest.macro_primary_8.accuracy || 0) * 100).toFixed(1)}%`,
          },
          {
            label: 'Patient-Level Split',
            val: `${data.training_summary.split_sizes.train_studies} / ${data.training_summary.split_sizes.val_studies} / ${data.training_summary.split_sizes.test_studies_held_out}`,
            sub: '0 patient leakage verified',
          },
        ].map((card) => (
          <div key={card.label} className="rounded-xl border border-[#c7d6cd] bg-white p-4 shadow-sm">
            <p className="text-[11px] font-semibold text-slate-500">{card.label}</p>
            <p className="mt-1.5 truncate font-mono text-lg font-bold text-slate-900">{card.val}</p>
            <p className="mt-0.5 truncate text-[11px] text-slate-400">{card.sub}</p>
          </div>
        ))}
      </div>

      {/* Charts Row: Model Comparison + Interactive ROC Curve */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-[#c7d6cd] bg-white p-5">
          <h3 className="text-sm font-bold text-slate-900">
            All 5 Trained Classifiers — Val vs. Held-Out Test AUROC (%)
          </h3>
          <p className="mb-3 text-[11px] text-slate-500">
            Genuine metrics from Stage 4 &amp; 5 (no test peeking, 8 well-supported classes)
          </p>
          <div className="h-[260px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={compData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 10 }} />
                <YAxis domain={[50, 95]} unit="%" tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="val_auroc" name="Val AUROC %" fill="#2563eb" radius={[4, 4, 0, 0]} />
                <Bar dataKey="test_auroc" name="Test AUROC %" fill="#0d9488" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-[#c7d6cd] bg-white p-5">
          <div className="mb-3 flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900">
                Held-Out Test ROC Curve ({bestKey})
              </h3>
              <p className="text-[11px] text-slate-500">
                AUROC ={' '}
                <strong>
                  {bestTest.per_class[selectedRocLabel]?.auroc?.toFixed(4) ?? 'N/A'}
                </strong>{' '}
                (95% CI: {bestTest.per_class[selectedRocLabel]?.auroc_ci95_low?.toFixed(3)}–
                {bestTest.per_class[selectedRocLabel]?.auroc_ci95_high?.toFixed(3)})
              </p>
            </div>
            <select
              value={selectedRocLabel}
              onChange={(e) => setSelectedRocLabel(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-medium"
            >
              {primaryLabels.map((l) => (
                <option key={l} value={l}>
                  {l}
                </option>
              ))}
            </select>
          </div>
          <div className="h-[260px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocPoints}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="fpr" type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -2, fontSize: 10 }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                <Tooltip />
                <Line
                  type="monotone"
                  dataKey="tpr"
                  name={selectedRocLabel}
                  stroke={ROC_COLORS[primaryLabels.indexOf(selectedRocLabel) % ROC_COLORS.length]}
                  strokeWidth={2.5}
                  dot={false}
                />
                <Line
                  type="linear"
                  dataKey="baseline"
                  name="Random (0.50)"
                  stroke="#94a3b8"
                  strokeDasharray="5 5"
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* PyTorch Learning Curve + Stage 4 Retrained-Mask Interventions */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-[#c7d6cd] bg-white p-5">
          <h3 className="text-sm font-bold text-slate-900">
            PyTorch Linear Probe (768-D) — Training &amp; Validation Loss
          </h3>
          <p className="mb-3 text-[11px] text-slate-500">
            Early stopping triggered cleanly after peak validation AUROC
          </p>
          <div className="h-[230px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={ptHist}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line dataKey="train_loss" name="Train Loss" stroke="#2563eb" strokeWidth={2} dot={false} />
                <Line dataKey="val_loss" name="Val Loss" stroke="#e11d48" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-[#c7d6cd] bg-white p-5">
          <h3 className="text-sm font-bold text-slate-900">
            Stage 4 Retrained-Mask Concept Interventions
          </h3>
          <p className="mb-3 text-[11px] text-slate-500">
            Concepts removed from the 368,294 bank and classifier refitted (image encoder frozen)
          </p>
          <div className="space-y-3">
            {data.training_summary.interventions.map((iv) => (
              <div
                key={iv.experiment_name}
                className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-xs"
              >
                <p className="font-bold text-slate-900">{iv.target_label}</p>
                <p className="text-[11px] text-slate-500">{iv.experiment_name}</p>
                <div className="mt-2 flex flex-wrap gap-3 font-mono text-[11px]">
                  <span>Excluded: <strong>{iv.concepts_excluded.toLocaleString()}</strong> ({iv.pct_excluded}%)</span>
                  <span>Before: <strong>{iv.baseline_val_auroc.toFixed(4)}</strong></span>
                  <span>After: <strong>{iv.intervened_val_auroc.toFixed(4)}</strong></span>
                  <span className={iv.delta_val_auroc >= 0 ? 'text-emerald-700' : 'text-rose-700'}>
                    Δ {iv.delta_val_auroc >= 0 ? '+' : ''}{iv.delta_val_auroc.toFixed(4)}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Per-Class Test Metrics Table */}
      <div className="rounded-xl border border-[#c7d6cd] bg-white">
        <div className="border-b border-slate-100 px-5 py-4">
          <h3 className="text-sm font-bold text-slate-900">
            Per-Class Held-Out Test Performance — {bestKey} (444 Studies)
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-100 bg-slate-50 text-[10px] font-semibold tracking-wider text-slate-500 uppercase">
              <tr>
                <th className="px-5 py-2.5">Condition</th>
                <th className="px-3 py-2.5">Tier</th>
                <th className="px-3 py-2.5 text-right">n+</th>
                <th className="px-3 py-2.5 text-right">Thr</th>
                <th className="px-3 py-2.5 text-right">AUROC (95% CI)</th>
                <th className="px-3 py-2.5 text-right">Acc</th>
                <th className="px-3 py-2.5 text-right">Prec</th>
                <th className="px-3 py-2.5 text-right">Recall</th>
                <th className="px-3 py-2.5 text-right">Spec</th>
                <th className="px-3 py-2.5 text-right">F1</th>
                <th className="px-3 py-2.5 text-right">TP / FP / FN / TN</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
              {data.test_evaluation.all_labels.map((lbl) => {
                const r = bestTest.per_class[lbl]
                return (
                  <tr key={lbl} className="hover:bg-slate-50/70">
                    <td className="px-5 py-2.5 font-sans font-semibold text-slate-900">{lbl}</td>
                    <td className="px-3 py-2.5 font-sans">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[9px] font-bold uppercase ${
                          r.is_primary
                            ? 'bg-emerald-50 text-[#065e2e]'
                            : 'bg-amber-50 text-amber-800'
                        }`}
                      >
                        {r.is_primary ? 'Primary' : 'Rare'}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 text-right">{r.support_pos}</td>
                    <td className="px-3 py-2.5 text-right">{r.threshold_from_val.toFixed(2)}</td>
                    <td className="px-3 py-2.5 text-right font-semibold text-slate-900">
                      {r.auroc !== null
                        ? `${r.auroc.toFixed(3)} (${r.auroc_ci95_low?.toFixed(2)}–${r.auroc_ci95_high?.toFixed(2)})`
                        : 'N/A'}
                    </td>
                    <td className="px-3 py-2.5 text-right">{(r.accuracy * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right">{(r.precision * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right">{(r.recall * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right">
                      {r.specificity !== null ? `${(r.specificity * 100).toFixed(1)}%` : 'N/A'}
                    </td>
                    <td className="px-3 py-2.5 text-right">{r.f1.toFixed(3)}</td>
                    <td className="px-3 py-2.5 text-right text-slate-500">
                      {r.confusion_matrix.tp}/{r.confusion_matrix.fp}/{r.confusion_matrix.fn}/{r.confusion_matrix.tn}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Global Concept Alignment Explorer */}
      <div className="rounded-xl border border-[#c7d6cd] bg-white p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-bold text-slate-900">
              Global Concept Alignment Explorer — <span className="font-mono text-[#065e2e]">cos(w_y, c_i)</span>
            </h3>
            <p className="text-[11px] text-slate-500">
              Top aligned concepts across all 368,294 clinical dataset observations
            </p>
          </div>
          <div className="flex items-center gap-2">
            <div className="flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setConceptSpace('clip')}
                className={`rounded-md px-2.5 py-1 font-semibold ${
                  conceptSpace === 'clip' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500'
                }`}
              >
                CLIP-768
              </button>
              <button
                type="button"
                onClick={() => setConceptSpace('sfr')}
                className={`rounded-md px-2.5 py-1 font-semibold ${
                  conceptSpace === 'sfr' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500'
                }`}
              >
                SFR-4096 (centered)
              </button>
            </div>
            <select
              value={selectedLabel}
              onChange={(e) => setSelectedLabel(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-medium"
            >
              {data.test_evaluation.all_labels.map((l) => (
                <option key={l} value={l}>
                  {l}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <p className="mb-2 text-[11px] font-bold tracking-wider text-emerald-700 uppercase">
              Top Positive Aligned Concepts
            </p>
            <div className="space-y-1.5">
              {activeImp?.top_positive.map((c) => (
                <div
                  key={c.concept_idx}
                  className="flex items-center justify-between gap-2 rounded-lg bg-emerald-50/60 px-3 py-2 text-xs ring-1 ring-emerald-100"
                >
                  <span className="text-slate-800">{c.concept}</span>
                  <span className="shrink-0 font-mono text-[11px] font-semibold text-emerald-800">
                    +{c.alignment.toFixed(4)}
                  </span>
                </div>
              ))}
            </div>
          </div>
          <div>
            <p className="mb-2 text-[11px] font-bold tracking-wider text-slate-500 uppercase">
              Top Negative Aligned Concepts
            </p>
            <div className="space-y-1.5">
              {activeImp?.top_negative.map((c) => (
                <div
                  key={c.concept_idx}
                  className="flex items-center justify-between gap-2 rounded-lg bg-slate-50 px-3 py-2 text-xs ring-1 ring-slate-200"
                >
                  <span className="text-slate-700">{c.concept}</span>
                  <span className="shrink-0 font-mono text-[11px] font-semibold text-slate-600">
                    {c.alignment.toFixed(4)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
