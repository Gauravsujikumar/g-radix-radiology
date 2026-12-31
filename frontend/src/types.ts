export interface Doctor {
  id: number
  email: string
  full_name: string
  department: string
  role: string
  license_id: string
}

export interface Patient {
  id: number
  patient_id: string
  full_name: string
  age: number
  gender: string
  department: string
  clinical_notes: string
  is_synthetic: number
  created_at: string
  exam_count?: number
  last_exam_date?: string | null
  conflict_count?: number
}

export interface Finding {
  condition: string
  probability: number
  threshold: number
  predicted_positive: boolean
  confidence_tier: 'High' | 'Moderate' | 'Low'
  is_primary_supported: boolean
}

export interface RetrievedConcept {
  rank: number
  concept_idx: number
  concept: string
  similarity: number
}

export interface ConceptContribution {
  concept_idx: number
  concept: string
  image_similarity: number
  class_alignment: number
  contribution_score: number
  direction: 'supports' | 'opposes'
}

export interface ConceptAblation {
  method: string
  note: string
  excluded_concepts: { concept_idx: number; concept: string }[]
  deltas: Record<string, number>
  ablated_probabilities: Record<string, number>
}

export interface SpatialHotspot {
  x_pct: number
  y_pct: number
  strength: number
  region: string
}

export interface AnatomyInfo {
  is_frontal_cxr: boolean
  view_warning: string | null
  cardiothoracic_ratio: number | null
  ctr_status: string
  contour_url: string
}

export interface HealthyReference {
  study_id: string
  label: string
  dataset: string
  report_excerpt: string
  image_url: string
  contour_url: string
  cardiothoracic_ratio: number | null
  ctr_status: string
  probabilities: Record<string, number>
}

export interface ConceptLocateResult {
  concept_text: string
  matched_condition: string
  overlay_url: string | null
  pin: { x_pct: number; y_pct: number; region: string } | null
  peak_strength?: number
  healthy_score?: number | null
  patient_score?: number | null
  diff_pct?: number | null
  healthy_ctr?: number | null
  patient_ctr?: number | null
  visual_difference?: string
  note: string
}

export interface OpenVocabDiseaseItem {
  disease: string
  similarity: number
  healthy_similarity: number | null
  delta_vs_healthy: number | null
  status: 'Strong signal' | 'Possible clue' | 'Low'
}

export interface OpenVocabScreening {
  exam_uid: string
  healthy_anchor_similarity: number
  diseases: OpenVocabDiseaseItem[]
}

export interface CustomDiseaseResult {
  exam_uid: string
  concept_text: string
  overlay_url: string
  similarity: number
  healthy_similarity: number | null
  delta_vs_healthy: number | null
  max_drop: number
  pin: { x_pct: number; y_pct: number; region: string } | null
  region: string
  note: string
}

export interface SpatialHeatmaps {
  engine?: string
  method: string
  grid_size: string
  note: string
  default_condition: string
  overlay_urls: Record<string, string>
  peak_regions: Record<string, string>
  hotspots?: Record<string, SpatialHotspot[]>
  anatomy?: AnatomyInfo
  probabilities?: Record<string, number>
  pdf_composite_path?: string
}

export interface ImageAnalysis {
  model_used: string
  image_embedding_dim: number
  concept_bank_size: number
  findings: Finding[]
  positive_predictions: string[]
  top_retrieved_concepts: RetrievedConcept[]
  per_prediction_concept_contributions: Record<string, ConceptContribution[]>
  global_class_aligned_concepts: Record<
    string,
    { rank: number; concept_idx: number; concept: string; alignment: number }[]
  >
  concept_ablation: ConceptAblation | null
  heatmaps?: SpatialHeatmaps | null
}

export interface ReportEvidenceItem {
  clause: string
  match: string
  polarity: 'positive' | 'negative' | 'uncertain'
}

export interface ReportAnalysis {
  cleaned_report: string
  positive_findings: string[]
  negative_findings: string[]
  uncertain_findings: string[]
  labels_raw: Record<string, number | null>
  evidence: Record<string, ReportEvidenceItem[]>
}

export interface ComparisonEntry {
  condition: string
  image_probability: number
  image_threshold: number
  image_predicted: 'positive' | 'negative'
  report_status: 'positive' | 'negative' | 'uncertain' | 'not_mentioned'
  is_primary_supported: boolean
  report_evidence: ReportEvidenceItem[]
  review_reason?: string
}

export interface ImageReportComparison {
  in_both: ComparisonEntry[]
  image_only: ComparisonEntry[]
  report_only: ComparisonEntry[]
  conflicting: ComparisonEntry[]
  concordant_negative: string[]
  requires_radiologist_review: boolean
  summary_counts: {
    in_both: number
    image_only: number
    report_only: number
    conflicting: number
    concordant_negative: number
  }
}

export interface Examination {
  id: number
  exam_uid: string
  patient_id: string
  patient_name?: string
  patient_age?: number
  patient_gender?: string
  patient_department?: string
  doctor_name: string
  exam_date: string
  modality: string
  clinical_indication: string
  xray_filename: string | null
  xray_url: string | null
  report_filename: string | null
  report_text: string
  status: string
  review_status: 'pending_review' | 'approved' | 'needs_followup' | 'flagged_discrepancy'
  reviewer_notes: string
  reviewed_by: string
  reviewed_at: string | null
  has_conflict: boolean
  pdf_available: boolean
  image_analysis: ImageAnalysis | null
  report_analysis: ReportAnalysis | null
  comparison: ImageReportComparison | null
  created_at: string
  updated_at: string
}

export interface DemoSample {
  study_id: string
  label: string
  target_condition: string
  image_filename: string
  preview_url: string
  report_text: string
}

export interface DashboardSummary {
  counts: {
    total_patients: number
    total_examinations: number
    pending_analyses: number
    completed_analyses: number
    conflict_flags: number
    approved_reports: number
  }
  recent_patients: Patient[]
  recent_examinations: Examination[]
}

export interface MetricsPayload {
  training_summary: {
    labels: string[]
    primary_labels: string[]
    rare_labels: string[]
    split_sizes: { train_studies: number; val_studies: number; test_studies_held_out: number }
    models: Record<
      string,
      {
        architecture: string
        feature_space: string
        val_primary_macro_auroc: number
        val_per_class_auroc: Record<string, number | null>
        best_C?: number
        best_epoch?: number
        epochs_run?: number
        train_seconds?: number
        history?: {
          epoch: number
          train_loss: number
          val_loss: number
          val_primary_macro_auroc: number
        }[]
      }
    >
    interventions: {
      experiment_name: string
      target_label: string
      concepts_total: number
      concepts_excluded: number
      pct_excluded: number
      baseline_val_auroc: number
      intervened_val_auroc: number
      delta_val_auroc: number
    }[]
  }
  test_evaluation: {
    best_model_key: string
    selection_rule: string
    test_set_studies: number
    primary_labels: string[]
    all_labels: string[]
    models: Record<
      string,
      {
        macro_primary_8: Record<string, number | null>
        per_class: Record<
          string,
          {
            is_primary: boolean
            support_pos: number
            support_neg: number
            threshold_from_val: number
            auroc: number | null
            auroc_ci95_low: number | null
            auroc_ci95_high: number | null
            accuracy: number
            precision: number
            recall: number
            specificity: number | null
            f1: number
            mcc: number
            confusion_matrix: { tn: number; fp: number; fn: number; tp: number }
          }
        >
      }
    >
    roc_curves_best_model: Record<string, { fpr: number[]; tpr: number[] }>
  }
  dataset_summary: Record<string, any>
  split_metadata: Record<string, any>
  concept_importance_clip_768: Record<
    string,
    {
      top_positive: { rank: number; concept_idx: number; concept: string; alignment: number }[]
      top_negative: { rank: number; concept_idx: number; concept: string; alignment: number }[]
    }
  >
  concept_importance_sfr_4096: Record<
    string,
    {
      top_positive: { rank: number; concept_idx: number; concept: string; alignment: number }[]
      top_negative: { rank: number; concept_idx: number; concept: string; alignment: number }[]
    }
  >
}
