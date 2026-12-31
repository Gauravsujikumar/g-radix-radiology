import React, { useState } from 'react'
import { AlertCircle, Eye, EyeOff, Lock, LogIn, Mail } from 'lucide-react'
import { api, storeSession } from '../api'
import type { Doctor } from '../types'

interface LoginPageProps {
  onSuccess: (doctor: Doctor) => void
  /** Controls the smooth cross-fade entrance from the splash refresh screen */
  revealed?: boolean
}

export function LoginPage({ onSuccess, revealed = true }: LoginPageProps) {
  const [email, setEmail] = useState('dr.gaurav@clearhospital.edu')
  const [password, setPassword] = useState('clear2026')
  const [showPassword, setShowPassword] = useState(false)
  const [rememberMe, setRememberMe] = useState(true)
  const [showHint, setShowHint] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setLoading(true)
    try {
      const res = await api.login(email, password)
      storeSession(res.token, res.doctor)
      onSuccess(res.doctor)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign-in failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="relative flex min-h-screen w-full items-center justify-center overflow-hidden bg-gradient-to-br from-[#f2faf4] via-white to-[#edf7f0]">
      {/* Crisp Emerald Wave Ribbons matching G-RADIX Login Mockup */}
      <svg
        className={`pointer-events-none absolute top-0 right-0 h-[48vh] w-[52vw] max-w-[780px] transition-all duration-1000 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          revealed ? 'translate-x-0 translate-y-0 opacity-100' : 'translate-x-10 -translate-y-8 opacity-0'
        }`}
        viewBox="0 0 800 420"
        fill="none"
        preserveAspectRatio="none"
      >
        <path d="M220 0C360 110 580 180 800 290V0H220Z" fill="#d9f2e1" opacity="0.65" />
        <path d="M380 0C510 110 660 190 800 265V0H380Z" fill="#46b655" opacity="0.45" />
        <path d="M510 0C620 90 720 155 800 220V0H510Z" fill="#0d6e35" opacity="0.92" />
      </svg>

      <svg
        className={`pointer-events-none absolute bottom-0 left-0 h-[38vh] w-[65vw] max-w-[980px] transition-all duration-1000 ease-[cubic-bezier(0.22,1,0.36,1)] ${
          revealed ? 'translate-x-0 translate-y-0 opacity-100' : '-translate-x-10 translate-y-8 opacity-0'
        }`}
        viewBox="0 0 960 360"
        fill="none"
        preserveAspectRatio="none"
      >
        <path d="M0 120C210 210 470 280 960 360H0V120Z" fill="#d4f0dc" opacity="0.72" />
        <path d="M0 190C190 250 410 305 740 360H0V190Z" fill="#48b849" opacity="0.65" />
        <path d="M0 250C150 285 300 325 510 360H0V250Z" fill="#0b6130" opacity="0.94" />
      </svg>

      {/* Main Split Container */}
      <div className="relative z-10 mx-auto flex w-full max-w-7xl flex-col items-center justify-between gap-6 px-4 py-8 sm:gap-10 sm:px-6 sm:py-12 lg:flex-row lg:gap-14 lg:px-10">
        {/* LEFT: Clean Official G-RADIX Logo (matches mockup cleanly) */}
        <div
          className={`flex w-full flex-col items-center justify-center transition-all duration-700 ease-[cubic-bezier(0.22,1,0.36,1)] lg:w-[58%] lg:items-start ${
            revealed ? 'translate-y-0 scale-100 opacity-100' : 'translate-y-6 scale-[0.95] opacity-0'
          }`}
        >
          <img
            src="/branding/gradix-logo-transparent.png"
            alt="G-RADIX Radiology AI"
            className="w-[260px] max-w-[85vw] drop-shadow-sm sm:w-[480px] lg:w-[660px]"
          />
        </div>

        {/* RIGHT: Clean Rounded White Sign In Card matching G-RADIX mockup */}
        <div
          className={`w-full max-w-[440px] rounded-[24px] border border-emerald-200/70 bg-white/95 p-6 shadow-[0_24px_65px_rgba(6,95,48,0.12)] backdrop-blur-md transition-all delay-100 duration-800 ease-[cubic-bezier(0.22,1,0.36,1)] sm:rounded-[28px] sm:p-10 ${
            revealed ? 'translate-x-0 translate-y-0 opacity-100' : 'translate-y-8 opacity-0 lg:translate-x-8 lg:translate-y-0'
          }`}
        >
          <div className="mb-7 text-center">
            <h1 className="text-3xl font-extrabold tracking-tight text-[#08542a]">Sign In</h1>
            <p className="mt-1.5 text-xs text-slate-500">
              Access your G-RADIX clinical radiology workstation
            </p>
          </div>

          {error && (
            <div className="mb-5 flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <div className="relative">
              <Mail className="pointer-events-none absolute top-1/2 left-4 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="Email or Username"
                className="w-full rounded-xl border border-slate-200 bg-white py-3.5 pr-4 pl-11 text-sm text-slate-800 outline-none transition placeholder:text-slate-400 focus:border-[#0d7a3e] focus:ring-3 focus:ring-emerald-500/15"
              />
            </div>

            <div className="relative">
              <Lock className="pointer-events-none absolute top-1/2 left-4 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type={showPassword ? 'text' : 'password'}
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Password"
                className="w-full rounded-xl border border-slate-200 bg-white py-3.5 pr-11 pl-11 text-sm text-slate-800 outline-none transition placeholder:text-slate-400 focus:border-[#0d7a3e] focus:ring-3 focus:ring-emerald-500/15"
              />
              <button
                type="button"
                onClick={() => setShowPassword((v) => !v)}
                className="absolute top-1/2 right-3.5 -translate-y-1/2 text-slate-400 transition hover:text-[#08542a]"
                aria-label={showPassword ? 'Hide password' : 'Show password'}
              >
                {showPassword ? <Eye className="h-4 w-4" /> : <EyeOff className="h-4 w-4" />}
              </button>
            </div>

            <div className="flex items-center justify-between pt-0.5 text-xs">
              <label className="flex cursor-pointer items-center gap-2 text-slate-600">
                <input
                  type="checkbox"
                  checked={rememberMe}
                  onChange={(e) => setRememberMe(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-300 accent-[#086332]"
                />
                Remember me
              </label>
              <button
                type="button"
                onClick={() => setShowHint((v) => !v)}
                className="font-semibold text-[#0d7a3e] hover:underline"
              >
                Forgot password?
              </button>
            </div>

            {showHint && (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 px-3.5 py-2.5 text-[11px] text-emerald-900">
                Demo accounts — Attending: <span className="font-mono font-semibold">dr.gaurav@clearhospital.edu</span> / <span className="font-mono font-semibold">clear2026</span>
                <br />
                Resident: <span className="font-mono font-semibold">dr.menon@clearhospital.edu</span> / <span className="font-mono font-semibold">resident2026</span>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="mt-2 flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#065e2e] to-[#0b7a3d] py-3.5 text-sm font-bold text-white shadow-[0_8px_22px_rgba(6,94,46,0.28)] transition hover:brightness-110 disabled:opacity-60"
            >
              <LogIn className="h-4 w-4" />
              {loading ? 'Signing In…' : 'Sign In'}
            </button>
          </form>
        </div>
      </div>
    </div>
  )
}
