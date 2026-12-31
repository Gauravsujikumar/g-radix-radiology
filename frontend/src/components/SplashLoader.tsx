import { useEffect, useRef, useState } from 'react'

interface SplashLoaderProps {
  /** Display duration before smooth cinematic dissolve (ignored when persistent=true) */
  minDurationMs?: number
  /** When true, stays continuously in the animated refresh state (for stuck/offline/error recovery) */
  persistent?: boolean
  label?: string
  /** Fires the moment the dissolve begins so the next screen can cross-fade in smoothly */
  onFadeStart?: () => void
  onDone?: () => void
}

export function SplashLoader({
  minDurationMs = 2600,
  persistent = false,
  label = 'Clinical Concept-Grounded Radiology AI',
  onFadeStart,
  onDone,
}: SplashLoaderProps) {
  const [fading, setFading] = useState(false)
  const [hidden, setHidden] = useState(false)
  const onFadeStartRef = useRef(onFadeStart)
  const onDoneRef = useRef(onDone)
  onFadeStartRef.current = onFadeStart
  onDoneRef.current = onDone

  const isFast = !persistent && minDurationMs <= 1000
  const fadeMs = isFast ? 280 : 680

  useEffect(() => {
    if (persistent) {
      setFading(false)
      setHidden(false)
      return
    }

    const t1 = setTimeout(() => {
      setFading(true)
      onFadeStartRef.current?.()
    }, minDurationMs)
    const t2 = setTimeout(() => {
      setHidden(true)
      onDoneRef.current?.()
    }, minDurationMs + fadeMs)

    return () => {
      clearTimeout(t1)
      clearTimeout(t2)
    }
  }, [minDurationMs, persistent, fadeMs])

  if (hidden && !persistent) return null

  return (
    <div
      className={`fixed inset-0 z-[100] flex flex-col items-center justify-center overflow-hidden bg-[radial-gradient(ellipse_at_center,_#ffffff_0%,_#f2faf4_52%,_#e1f3e7_100%)] transition-all ease-[cubic-bezier(0.22,1,0.36,1)] ${
        isFast ? 'splash-fast duration-250' : 'duration-700'
      } ${
        fading && !persistent
          ? 'pointer-events-none scale-[1.05] opacity-0 blur-[3px]'
          : 'scale-100 opacity-100 blur-0'
      }`}
    >
      {/* Floating Soft Emerald Bokeh Orbs */}
      <div className="anim-float-a pointer-events-none absolute top-[18%] left-[18%] h-72 w-72 rounded-full bg-[#45b618]/12 blur-3xl" />
      <div className="anim-float-b pointer-events-none absolute right-[16%] bottom-[20%] h-80 w-80 rounded-full bg-[#065f30]/12 blur-3xl" />

      {/* Subtle Precision Radiology Grid Backdrop */}
      <div
        className="pointer-events-none absolute inset-0 opacity-[0.36]"
        style={{
          backgroundImage:
            'linear-gradient(to right, rgba(6,95,48,0.055) 1px, transparent 1px), linear-gradient(to bottom, rgba(6,95,48,0.055) 1px, transparent 1px)',
          backgroundSize: '44px 44px',
          maskImage: 'radial-gradient(ellipse at center, black 35%, transparent 82%)',
          WebkitMaskImage: 'radial-gradient(ellipse at center, black 35%, transparent 82%)',
        }}
      />

      {/* Corner Frame Brackets */}
      <div className="pointer-events-none absolute inset-6 hidden sm:block">
        <span className="absolute top-0 left-0 h-8 w-8 rounded-tl-lg border-t-2 border-l-2 border-[#086332]/25" />
        <span className="absolute top-0 right-0 h-8 w-8 rounded-tr-lg border-t-2 border-r-2 border-[#086332]/25" />
        <span className="absolute bottom-0 left-0 h-8 w-8 rounded-bl-lg border-b-2 border-l-2 border-[#086332]/25" />
        <span className="absolute right-0 bottom-0 h-8 w-8 rounded-br-lg border-r-2 border-b-2 border-[#086332]/25" />
      </div>

      {/* Sweeping Emerald X-Ray Horizon Scan Beam */}
      <div className="anim-scan-sweep pointer-events-none absolute inset-x-0 top-0 h-28 bg-gradient-to-b from-transparent via-[#45b618]/14 to-[#065f30]/22" />
      <div className="anim-scan-sweep pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-transparent via-[#3fb619] to-transparent shadow-[0_0_24px_rgba(63,182,25,0.9)]" />

      {/* Layered Sweeping Brand Waves */}
      <svg
        className="anim-wave-tr pointer-events-none absolute top-0 right-0 h-[50vh] w-[58vw] max-w-[960px]"
        viewBox="0 0 800 420"
        fill="none"
        preserveAspectRatio="none"
      >
        <path d="M160 0C325 125 565 195 800 315V0H160Z" fill="#d3f0dc" opacity="0.65" />
        <path d="M330 0C480 118 645 196 800 278V0H330Z" fill="#46b655" opacity="0.44" />
        <path d="M475 0C600 96 710 160 800 228V0H475Z" fill="#085e2e" opacity="0.93" />
      </svg>

      <svg
        className="anim-wave-bl pointer-events-none absolute bottom-0 left-0 h-[44vh] w-[68vw] max-w-[1140px]"
        viewBox="0 0 960 360"
        fill="none"
        preserveAspectRatio="none"
      >
        <path d="M0 100C220 205 495 278 960 360H0V100Z" fill="#d0efda" opacity="0.72" />
        <path d="M0 175C195 245 415 304 750 360H0V175Z" fill="#45b618" opacity="0.58" />
        <path d="M0 245C155 282 305 322 520 360H0V245Z" fill="#065328" opacity="0.96" />
      </svg>

      {/* Dual Counter-Rotating Radiology Reticle Rings + Glowing Orbital Nodes */}
      <div className="pointer-events-none absolute flex items-center justify-center">
        <div className="anim-ring-1 h-[360px] w-[360px] rounded-full border-2 border-[#45b618]/40 sm:h-[460px] sm:w-[460px]" />
      </div>
      <div className="pointer-events-none absolute flex items-center justify-center">
        <div className="anim-ring-2 h-[360px] w-[360px] rounded-full border border-[#065f30]/30 sm:h-[460px] sm:w-[460px]" />
      </div>
      <div className="pointer-events-none absolute flex items-center justify-center">
        <div className="anim-spin-slow relative h-[430px] w-[430px] rounded-full border border-dashed border-[#0d7a3e]/30 sm:h-[560px] sm:w-[560px]">
          <span className="absolute -top-1.5 left-1/2 h-3 w-3 -translate-x-1/2 rounded-full bg-[#45b618] shadow-[0_0_14px_rgba(69,182,24,0.95)]" />
          <span className="absolute -bottom-1.5 left-1/2 h-2.5 w-2.5 -translate-x-1/2 rounded-full bg-[#065f30] shadow-[0_0_12px_rgba(6,95,48,0.85)]" />
        </div>
      </div>
      <div className="pointer-events-none absolute flex items-center justify-center">
        <div className="anim-spin-reverse relative h-[500px] w-[500px] rounded-full border border-[#0d7a3e]/12 sm:h-[650px] sm:w-[650px]">
          <span className="absolute top-1/2 -right-1 h-2 w-2 -translate-y-1/2 rounded-full bg-[#3fb619]/75 shadow-[0_0_10px_rgba(63,182,25,0.8)]" />
        </div>
      </div>

      {/* Centerpiece Showcase */}
      <div className="relative z-10 flex flex-col items-center px-6 text-center">
        {/* Soft Luminous Halo Behind Logo */}
        <div className="pointer-events-none absolute top-4 h-36 w-[380px] rounded-full bg-white/85 blur-2xl" />

        {/* Full-Res Transparent G-RADIX Logo with Shimmer Sweep */}
        <div className="anim-logo-pop relative overflow-hidden rounded-2xl px-5 py-2.5">
          <img
            src="/branding/gradix-logo-transparent.png"
            alt="G-RADIX Radiology AI"
            className="w-[310px] max-w-[82vw] drop-shadow-[0_14px_34px_rgba(6,95,48,0.18)] sm:w-[490px]"
          />
          <div className="anim-shimmer pointer-events-none absolute inset-y-0 left-0 w-28 bg-gradient-to-r from-transparent via-white/85 to-transparent" />
        </div>

        {/* Subtitle Reveal */}
        <p className="anim-text-up mt-2 text-[11px] font-bold text-[#065f30] uppercase sm:text-xs">
          {label}
        </p>

        {/* Crisp Animated ECG / Diagnostic Pulse Line */}
        <svg className="mt-5 h-11 w-[270px] sm:w-[390px]" viewBox="0 0 390 46" fill="none">
          <defs>
            <linearGradient id="gradixEcg2" x1="0" y1="0" x2="390" y2="0" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#065f30" stopOpacity="0.06" />
              <stop offset="40%" stopColor="#45b618" />
              <stop offset="72%" stopColor="#065f30" />
              <stop offset="100%" stopColor="#45b618" stopOpacity="0.08" />
            </linearGradient>
          </defs>
          <path
            d="M0 24 H95 L112 24 L123 9 L137 40 L153 4 L167 33 L178 24 H228 L242 13 L255 29 L268 24 H390"
            stroke="url(#gradixEcg2)"
            strokeWidth="3"
            strokeLinecap="round"
            strokeLinejoin="round"
            className="anim-ecg"
          />
        </svg>
      </div>
    </div>
  )
}
