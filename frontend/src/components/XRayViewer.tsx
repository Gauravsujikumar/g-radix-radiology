import { useState } from 'react'
import { formatConditionLabel } from '../utils/labels'
import {
  Contrast,
  Eye,
  EyeOff,
  Flame,
  MapPin,
  Maximize2,
  Minimize2,
  RotateCcw,
  Sun,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'

export interface XRayPin {
  id: number
  label: string
  score?: number
  x_pct: number
  y_pct: number
  region: string
  active?: boolean
  color?: 'rose' | 'amber' | 'teal'
}

interface XRayViewerProps {
  src: string | null
  title?: string
  subtitle?: string
  heightClass?: string
  overlaySrc?: string | null
  overlayLabel?: string | null
  overlayVisible?: boolean
  onToggleOverlay?: () => void
  contourSrc?: string | null
  contourVisible?: boolean
  onToggleContour?: () => void
  pins?: XRayPin[]
  pinsVisible?: boolean
  onTogglePins?: () => void
  onSelectPin?: (label: string) => void
}

const PIN_STYLES: Record<'rose' | 'amber' | 'teal', { dot: string; ring: string; tag: string }> = {
  rose: {
    dot: 'bg-rose-500 text-white ring-2 ring-white',
    ring: 'bg-rose-500/40',
    tag: 'border-rose-400/60 bg-slate-950/90 text-rose-100',
  },
  amber: {
    dot: 'bg-amber-400 text-slate-950 ring-2 ring-white',
    ring: 'bg-amber-400/40',
    tag: 'border-amber-400/60 bg-slate-950/90 text-amber-100',
  },
  teal: {
    dot: 'bg-teal-400 text-slate-950 ring-2 ring-white',
    ring: 'bg-teal-400/40',
    tag: 'border-teal-400/60 bg-slate-950/90 text-teal-100',
  },
}

export function XRayViewer({
  src,
  title = 'Chest Radiograph',
  subtitle = '448×448 Radiograph Input',
  heightClass = 'h-[480px]',
  overlaySrc = null,
  overlayLabel = null,
  overlayVisible = false,
  onToggleOverlay,
  contourSrc = null,
  contourVisible = false,
  onToggleContour,
  pins = [],
  pinsVisible = true,
  onTogglePins,
  onSelectPin,
}: XRayViewerProps) {
  const [zoom, setZoom] = useState(1)
  const [brightness, setBrightness] = useState(100)
  const [contrast, setContrast] = useState(108)
  const [inverted, setInverted] = useState(false)
  const [overlayOpacity, setOverlayOpacity] = useState(55)
  const [fullscreen, setFullscreen] = useState(false)

  const reset = () => {
    setZoom(1)
    setBrightness(100)
    setContrast(108)
    setInverted(false)
    setOverlayOpacity(55)
  }

  const filterStyle = `brightness(${brightness}%) contrast(${contrast}%) ${
    inverted ? 'invert(1)' : ''
  }`

  const showOverlay = Boolean(overlaySrc && overlayVisible)
  const showContour = Boolean(contourSrc && contourVisible)
  const showPins = Boolean(pins.length > 0 && pinsVisible)

  const viewerBody = (
    <div
      className={`flex flex-col overflow-hidden rounded-2xl border border-slate-800/90 bg-[#090d16] text-slate-200 shadow-lg ${
        fullscreen ? 'fixed inset-4 z-50 h-auto' : ''
      }`}
    >
      {/* Minimal Clean Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-slate-950/90 px-3 py-2.5 sm:px-4">
        <div className="min-w-0">
          <p className="truncate text-xs font-semibold text-slate-100">{title}</p>
          <p className="truncate font-mono text-[10px] text-slate-400">{subtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-1">
          {contourSrc && onToggleContour && (
            <button
              type="button"
              onClick={onToggleContour}
              className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                showContour
                  ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/50'
                  : 'bg-slate-800/80 text-slate-400 hover:text-white'
              }`}
              title="Toggle Segmented Lung & Heart Outlines"
            >
              Lungs/Heart
            </button>
          )}
          {pins.length > 0 && onTogglePins && (
            <button
              type="button"
              onClick={onTogglePins}
              className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                showPins
                  ? 'bg-rose-500/20 text-rose-200 ring-1 ring-rose-400/50'
                  : 'bg-slate-800/80 text-slate-400 hover:text-white'
              }`}
              title="Toggle Defect Location Pins"
            >
              <MapPin className="h-3.5 w-3.5" />
              Pins
            </button>
          )}
          {overlaySrc && onToggleOverlay && (
            <button
              type="button"
              onClick={onToggleOverlay}
              className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                showOverlay
                  ? 'bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/50'
                  : 'bg-slate-800/80 text-slate-400 hover:text-white'
              }`}
              title="Toggle Spatial Heatmap"
            >
              {showOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              Heat
            </button>
          )}
          <div className="mx-1 h-4 w-px bg-slate-800" />
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.75, +(z - 0.25).toFixed(2)))}
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
            title="Zoom Out"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <span className="w-9 text-center font-mono text-[10px] text-slate-300">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(3, +(z + 0.25).toFixed(2)))}
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
            title="Zoom In"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setInverted((v) => !v)}
            className={`rounded-md px-2 py-1 text-[11px] font-medium transition ${
              inverted
                ? 'bg-teal-500/20 text-teal-300 ring-1 ring-teal-500/40'
                : 'text-slate-400 hover:bg-slate-800 hover:text-white'
            }`}
            title="Invert Grayscale"
          >
            Inv
          </button>
          <button
            type="button"
            onClick={reset}
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
            title="Reset View"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setFullscreen((f) => !f)}
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
            title="Toggle Fullscreen"
          >
            {fullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </button>
        </div>
      </div>

      {/* Radiograph + Aligned Heatmap + Bold PACS ROI Target Ring */}
      <div
        className={`relative flex items-center justify-center overflow-auto bg-[#06090f] p-3 ${
          fullscreen ? 'flex-1' : heightClass
        }`}
      >
        {src ? (
          <div
            className="relative inline-block leading-none"
            style={{
              transform: `scale(${zoom})`,
              transformOrigin: 'center center',
              transition: 'transform 140ms ease-out',
            }}
          >
            <img
              src={src}
              alt={title}
              style={{ filter: filterStyle }}
              className={`block h-auto w-auto max-w-full select-none rounded ${
                fullscreen ? 'max-h-[76vh]' : 'max-h-[456px]'
              }`}
            />

            {/* Real PSPNet Segmented Lung (green) & Heart (amber) Contours */}
            {showContour && contourSrc && (
              <img
                src={contourSrc}
                alt="Lung and heart anatomy contours"
                className="pointer-events-none absolute inset-0 h-full w-full select-none rounded opacity-90"
              />
            )}

            {/* Smooth Cross-Fading Heatmap Overlay (exact pixel-for-pixel match with img wrapper) */}
            {showOverlay && overlaySrc && (
              <img
                key={overlaySrc}
                src={overlaySrc}
                alt={overlayLabel || 'Spatial attribution heatmap'}
                style={{ '--hm-opacity': overlayOpacity / 100 } as React.CSSProperties}
                className="anim-xray-swap pointer-events-none absolute inset-0 h-full w-full select-none rounded transition-opacity duration-200"
              />
            )}

            {/* Bold Radiology ROI Target Circle on Active Finding (zero overlapping dots!) */}
            {showPins && (() => {
              const activePin = pins.find((p) => p.active) || pins[0]
              if (!activePin) return null
              const isRose = activePin.color === 'rose' || !activePin.color
              const isAmber = activePin.color === 'amber'
              const ringBorder = isRose
                ? 'border-rose-400 shadow-[0_0_24px_rgba(244,63,94,0.65)]'
                : isAmber
                  ? 'border-amber-300 shadow-[0_0_24px_rgba(251,191,36,0.65)]'
                  : 'border-teal-300 shadow-[0_0_24px_rgba(45,212,191,0.6)]'
              const badgeBg = isRose
                ? 'bg-rose-500 text-white'
                : isAmber
                  ? 'bg-amber-400 text-slate-950'
                  : 'bg-teal-400 text-slate-950'
              const placeLeft = activePin.x_pct > 55
              const placeAbove = activePin.y_pct > 70

              // Only show subtle secondary dots if they are clearly separated (> 16% away)
              const secondaryPins = pins.filter((p) => {
                if (p.label === activePin.label) return false
                const dist = Math.hypot(p.x_pct - activePin.x_pct, p.y_pct - activePin.y_pct)
                return dist >= 16
              })

              return (
                <>
                  {secondaryPins.map((pin) => (
                    <button
                      key={`sec-${pin.id}-${pin.label}`}
                      type="button"
                      onClick={() => onSelectPin?.(pin.label)}
                      style={{ left: `${pin.x_pct}%`, top: `${pin.y_pct}%` }}
                      className="absolute z-10 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 cursor-pointer items-center justify-center rounded-full bg-slate-900/80 text-xs font-extrabold text-white ring-2 ring-white/85 shadow-lg transition hover:scale-110"
                      title={`${pin.id}. ${pin.label} — click to inspect`}
                    >
                      {pin.id}
                    </button>
                  ))}

                  {/* Primary Active ROI Target Zone (glides smoothly between concepts/diseases!) */}
                  <div
                    style={{ left: `${activePin.x_pct}%`, top: `${activePin.y_pct}%` }}
                    className="pointer-events-none absolute z-20 -translate-x-1/2 -translate-y-1/2 transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)]"
                  >
                    {/* Large pulsing outer halo */}
                    <div
                      className={`h-24 w-24 rounded-full border-[3px] border-dashed ${ringBorder} animate-pulse`}
                      style={{ animationDuration: '2.4s' }}
                    />
                    {/* Crisp inner focus ring + crosshair ticks */}
                    <div className="pointer-events-none absolute inset-4 rounded-full border border-white/80" />
                    <div className="pointer-events-none absolute top-1/2 left-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white shadow" />

                    {/* Large Numbered Callout Badge */}
                    <div
                      className={`absolute -top-3.5 -right-3.5 flex h-9 w-9 items-center justify-center rounded-full text-sm font-black ring-2 ring-white shadow-[0_4px_14px_rgba(0,0,0,0.7)] ${badgeBg}`}
                    >
                      {activePin.id}
                    </div>

                      {/* Clean Attached Label Pill */}
                    <div
                      className={`absolute whitespace-nowrap rounded-lg border border-white/25 bg-slate-950/92 px-3 py-1.5 text-xs font-bold text-white shadow-xl backdrop-blur-sm ${
                        placeLeft ? 'right-[calc(100%+12px)]' : 'left-[calc(100%+12px)]'
                      } ${placeAbove ? 'bottom-0' : 'top-1/2 -translate-y-1/2'}`}
                    >
                      <span>{formatConditionLabel(activePin.label)}</span>
                      {activePin.score !== undefined && (
                        <span className="ml-1.5 font-mono text-amber-300">
                          {(activePin.score * 100).toFixed(0)}%
                        </span>
                      )}
                      {isAmber && (
                        <span className="ml-1.5 rounded bg-amber-400/25 px-1.5 py-0.5 text-[9px] font-semibold text-amber-200 uppercase">
                          Approx
                        </span>
                      )}
                    </div>
                  </div>
                </>
              )
            })()}
          </div>
        ) : (
          <div className="text-center text-xs text-slate-500">No radiograph loaded</div>
        )}

        {/* Radiological Side Orientation */}
        {src && (
          <>
            <span className="pointer-events-none absolute top-3 left-3 rounded bg-black/60 px-1.5 py-0.5 font-mono text-[10px] font-bold text-slate-300">
              R
            </span>
            <span className="pointer-events-none absolute top-3 right-3 rounded bg-black/60 px-1.5 py-0.5 font-mono text-[10px] font-bold text-slate-300">
              L
            </span>
          </>
        )}

        {/* Compact Bottom Scale when Heatmap ON */}
        {showOverlay && (
          <div className="pointer-events-none absolute right-3 bottom-3 flex items-center gap-2 rounded-full bg-slate-950/80 px-2.5 py-1 backdrop-blur-sm">
            <span className="font-mono text-[9px] text-slate-400">Low</span>
            <div
              className="h-1.5 w-14 rounded-full"
              style={{
                background:
                  'linear-gradient(90deg, rgba(48,18,59,0.2) 0%, #28bbec 38%, #a2fc3c 65%, #fb8022 85%, #dc2626 100%)',
              }}
            />
            <span className="font-mono text-[9px] text-slate-200">High</span>
          </div>
        )}
      </div>

      {/* Slim Windowing Sliders */}
      <div
        className={`grid gap-2.5 border-t border-slate-800/80 bg-slate-950/90 px-3 py-2 text-[11px] sm:gap-4 sm:px-4 ${
          overlaySrc ? 'grid-cols-3' : 'grid-cols-2'
        }`}
      >
        <label className="flex min-w-0 items-center gap-1.5 text-slate-400 sm:gap-2">
          <Sun className="h-3.5 w-3.5 shrink-0 text-slate-500" />
          <input
            type="range"
            min={50}
            max={175}
            value={brightness}
            onChange={(e) => setBrightness(Number(e.target.value))}
            className="h-1 w-full min-w-0 flex-1 cursor-pointer accent-teal-400"
            title="Brightness"
          />
        </label>
        <label className="flex min-w-0 items-center gap-1.5 text-slate-400 sm:gap-2">
          <Contrast className="h-3.5 w-3.5 shrink-0 text-slate-500" />
          <input
            type="range"
            min={60}
            max={220}
            value={contrast}
            onChange={(e) => setContrast(Number(e.target.value))}
            className="h-1 w-full min-w-0 flex-1 cursor-pointer accent-teal-400"
            title="Contrast"
          />
        </label>
        {overlaySrc && (
          <label className="flex min-w-0 items-center gap-1.5 text-slate-400 sm:gap-2">
            <Flame className={`h-3.5 w-3.5 shrink-0 ${showOverlay ? 'text-amber-400' : 'text-slate-500'}`} />
            <input
              type="range"
              min={15}
              max={95}
              value={overlayOpacity}
              onChange={(e) => setOverlayOpacity(Number(e.target.value))}
              className="h-1 w-full min-w-0 flex-1 cursor-pointer accent-amber-400"
              title="Heatmap opacity"
            />
          </label>
        )}
      </div>
    </div>
  )

  if (fullscreen) {
    return (
      <>
        <div
          className="fixed inset-0 z-40 bg-slate-950/80 backdrop-blur-sm"
          onClick={() => setFullscreen(false)}
        />
        {viewerBody}
      </>
    )
  }

  return viewerBody
}
