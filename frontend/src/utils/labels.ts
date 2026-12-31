/**
 * Maps raw dataset/model class names to clearer clinical display labels in the UI.
 * Internal API keys, SQLite records, and trained model labels remain unchanged.
 */
const DISPLAY_LABELS: Record<string, string> = {
  'Support Devices': 'Medical Tubes / Implants',
}

export function formatConditionLabel(label: string | null | undefined): string {
  if (!label) return ''
  return DISPLAY_LABELS[label] ?? label
}
