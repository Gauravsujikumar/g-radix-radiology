import React, { useEffect, useRef, useState } from 'react'
import {
  BarChart3,
  Bell,
  ChevronDown,
  FileText,
  Home,
  LogOut,
  Menu,
  ScanLine,
  Search,
  UserPlus,
  X,
} from 'lucide-react'
import type { Doctor } from '../types'

export type RouteKey =
  | 'dashboard'
  | 'examine'
  | 'patients'
  | 'register'
  | 'metrics'
  | 'analysis'

interface LayoutProps {
  doctor: Doctor
  activeRoute: RouteKey
  onNavigate: (route: RouteKey) => void
  onSearchSubmit?: (query: string) => void
  onLogout: () => void
  children: React.ReactNode
  pageTitle: string
  pageSubtitle?: string
  headerRight?: React.ReactNode
  /** Smooth reveal transition when entering from the SplashLoader */
  revealed?: boolean
}

const NAV_ITEMS: { key: RouteKey; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { key: 'dashboard', label: 'Dashboard', icon: Home },
  { key: 'examine', label: 'Analyze Scan', icon: ScanLine },
  { key: 'patients', label: 'Reports', icon: FileText },
  { key: 'register', label: 'Add Patient', icon: UserPlus },
  { key: 'metrics', label: 'Model Metrics', icon: BarChart3 },
]

function getShortName(fullName: string): string {
  const cleaned = fullName.replace(/^Dr\.\s*/i, '').trim()
  return cleaned.split(/\s+/)[0] || fullName
}

export function Layout({
  doctor,
  activeRoute,
  onNavigate,
  onSearchSubmit,
  onLogout,
  children,
  pageTitle,
  pageSubtitle,
  headerRight,
  revealed = true,
}: LayoutProps) {
  const [searchVal, setSearchVal] = useState('')
  const [menuOpen, setMenuOpen] = useState(false)
  const [bellOpen, setBellOpen] = useState(false)
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const menuRef = useRef<HTMLDivElement>(null)
  const bellRef = useRef<HTMLDivElement>(null)

  const shortName = getShortName(doctor.full_name)
  const initial = shortName.charAt(0).toUpperCase() || 'D'

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) setMenuOpen(false)
      if (bellRef.current && !bellRef.current.contains(e.target as Node)) setBellOpen(false)
    }
    document.addEventListener('mousedown', onDocClick)
    return () => document.removeEventListener('mousedown', onDocClick)
  }, [])

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault()
    onSearchSubmit?.(searchVal.trim())
  }

  return (
    <div className="flex min-h-screen w-full overflow-x-clip bg-[#e3ece7]">
      {/* Mobile Drawer Backdrop */}
      {mobileNavOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-950/40 backdrop-blur-[2px] lg:hidden"
          onClick={() => setMobileNavOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Responsive G-RADIX Sidebar: slide-over drawer on mobile/tablet, fixed rail on desktop */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-[236px] max-w-[82vw] flex-col overflow-hidden border-r border-[#c7d6cd] bg-white shadow-[4px_0_24px_rgba(6,55,28,0.08)] transition-all duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] lg:z-30 lg:duration-700 ${
          mobileNavOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
        } ${revealed ? 'lg:opacity-100' : 'lg:-translate-x-6 lg:opacity-0'}`}
      >
        {/* Subtle Bottom-Left Mint Wave Decoration */}
        <svg
          className="pointer-events-none absolute bottom-0 left-0 h-52 w-full"
          viewBox="0 0 240 200"
          fill="none"
          preserveAspectRatio="none"
        >
          <path d="M0 95 C65 65 130 135 240 110 V200 H0 Z" fill="#d9efe1" opacity="0.85" />
          <path d="M0 135 C85 110 155 168 240 148 V200 H0 Z" fill="#b4dfc3" opacity="0.7" />
        </svg>

        {/* Official G-RADIX Logo directly on white */}
        <div className="relative z-10 flex items-center justify-between px-5 pt-6 pb-7">
          <button
            type="button"
            onClick={() => {
              onNavigate('dashboard')
              setMobileNavOpen(false)
            }}
            className="flex min-w-0 items-center focus:outline-none"
          >
            <img
              src="/branding/gradix-logo-transparent.png"
              alt="G-RADIX Radiology AI"
              className="h-10 w-auto max-w-full object-contain sm:h-11"
            />
          </button>
          <button
            type="button"
            onClick={() => setMobileNavOpen(false)}
            className="ml-2 rounded-lg p-1.5 text-slate-500 hover:bg-emerald-50 hover:text-[#065e2e] lg:hidden"
            aria-label="Close navigation menu"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Rounded Pill Navigation */}
        <nav className="relative z-10 flex-1 space-y-1.5 px-3.5">
          {NAV_ITEMS.map(({ key, label, icon: Icon }) => {
            const active =
              activeRoute === key || (key === 'patients' && activeRoute === 'analysis')
            return (
              <button
                key={key}
                type="button"
                onClick={() => {
                  onNavigate(key)
                  setMobileNavOpen(false)
                }}
                className={`group flex w-full items-center gap-3 rounded-xl px-4 py-3 text-[13.5px] font-semibold transition-all ${
                  active
                    ? 'bg-[#065e2e] text-white shadow-[0_6px_16px_rgba(6,94,46,0.22)]'
                    : 'text-slate-700 hover:bg-emerald-50/80 hover:text-[#065e2e]'
                }`}
              >
                <Icon
                  className={`h-[18px] w-[18px] shrink-0 ${
                    active ? 'text-white' : 'text-slate-500 group-hover:text-[#065e2e]'
                  }`}
                />
                <span className="truncate">{label}</span>
              </button>
            )
          })}
        </nav>

        {/* Subtle Footer Action (matches Settings slot in mockup) */}
        <div className="relative z-10 px-3.5 pb-6 pt-3">
          <button
            type="button"
            onClick={onLogout}
            className="flex w-full items-center gap-3 rounded-xl px-4 py-2.5 text-[13px] font-medium text-slate-600 transition hover:bg-white/80 hover:text-rose-600"
          >
            <LogOut className="h-[17px] w-[17px] shrink-0" />
            <span>Sign Out</span>
          </button>
        </div>
      </aside>

      {/* Main Content Area — full width on mobile/tablet, offset by sidebar on desktop */}
      <div className="flex min-h-screen w-full min-w-0 flex-1 flex-col lg:ml-[236px]">
        {/* Clean Top Bar with mobile hamburger menu */}
        <header className="sticky top-0 z-20 flex h-[64px] items-center justify-between gap-2 border-b border-[#c9d8cf] bg-white/95 px-3.5 shadow-[0_2px_12px_rgba(6,55,28,0.04)] backdrop-blur-md sm:px-6 lg:h-[72px] lg:px-8">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-[#c7d6cd] bg-[#f4f8f5] text-[#065e2e] transition hover:bg-emerald-50 lg:hidden"
              aria-label="Open navigation menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="min-w-0">
              {activeRoute !== 'dashboard' ? (
                <>
                  <h1 className="truncate text-[15px] font-bold tracking-tight text-slate-900 sm:text-[17px]">
                    {pageTitle}
                  </h1>
                  {pageSubtitle && (
                    <p className="hidden truncate text-[11.5px] text-slate-500 sm:block">
                      {pageSubtitle}
                    </p>
                  )}
                </>
              ) : (
                <img
                  src="/branding/gradix-logo-transparent.png"
                  alt="G-RADIX"
                  className="h-8 w-auto object-contain lg:hidden"
                />
              )}
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-1.5 sm:gap-3 lg:gap-4">
            <div className="hidden sm:block">{headerRight}</div>

            {/* Search Pill */}
            <form onSubmit={handleSearch} className="relative hidden md:block">
              <Search className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={searchVal}
                onChange={(e) => setSearchVal(e.target.value)}
                placeholder="Search..."
                className="w-[180px] rounded-full border border-[#c7d6cd] bg-[#f3f7f4] py-2 pr-4 pl-10 text-xs text-slate-800 outline-none transition placeholder:text-slate-400 focus:w-[240px] focus:border-[#0b7a3d] focus:bg-white focus:ring-2 focus:ring-emerald-500/15 lg:w-[220px] lg:focus:w-[260px]"
              />
            </form>

            {/* Notification Bell */}
            <div className="relative" ref={bellRef}>
              <button
                type="button"
                onClick={() => setBellOpen((v) => !v)}
                className="relative flex h-9 w-9 items-center justify-center rounded-full text-slate-600 transition hover:bg-emerald-50 hover:text-[#065e2e]"
                aria-label="Notifications"
              >
                <Bell className="h-[19px] w-[19px]" />
                <span className="absolute top-1.5 right-1.5 h-2 w-2 rounded-full bg-[#3fb619] ring-2 ring-white" />
              </button>
              {bellOpen && (
                <div className="absolute right-0 mt-2 w-72 max-w-[calc(100vw-2rem)] rounded-2xl border border-slate-100 bg-white p-4 shadow-[0_14px_38px_rgba(15,23,42,0.1)]">
                  <p className="text-xs font-bold text-slate-900">Clinical Alerts</p>
                  <p className="mt-1.5 text-[11.5px] leading-relaxed text-slate-500">
                    All AI outputs are draft decision-support aids requiring qualified radiologist
                    review before clinical use.
                  </p>
                  <button
                    type="button"
                    onClick={() => {
                      setBellOpen(false)
                      onNavigate('patients')
                    }}
                    className="mt-3 text-xs font-semibold text-[#065e2e] hover:underline"
                  >
                    Open patient reports →
                  </button>
                </div>
              )}
            </div>

            {/* Doctor Avatar Dropdown */}
            <div className="relative" ref={menuRef}>
              <button
                type="button"
                onClick={() => setMenuOpen((v) => !v)}
                className="flex items-center gap-2.5 rounded-full py-1 pr-2 pl-1 transition hover:bg-slate-50"
              >
                <span className="flex h-8 w-8 items-center justify-center rounded-full bg-[#065e2e] text-xs font-bold text-white shadow-sm">
                  {initial}
                </span>
                <span className="hidden text-xs font-semibold text-slate-800 md:inline">
                  {shortName}
                </span>
                <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
              </button>

              {menuOpen && (
                <div className="absolute right-0 mt-2 w-56 rounded-2xl border border-slate-100 bg-white p-2 shadow-[0_14px_38px_rgba(15,23,42,0.1)]">
                  <div className="border-b border-slate-100 px-3 py-2.5">
                    <p className="truncate text-xs font-bold text-slate-900">{doctor.full_name}</p>
                    <p className="truncate text-[11px] text-slate-500">{doctor.department}</p>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setMenuOpen(false)
                      onLogout()
                    }}
                    className="mt-1 flex w-full items-center gap-2 rounded-xl px-3 py-2 text-xs font-medium text-rose-600 transition hover:bg-rose-50"
                  >
                    <LogOut className="h-3.5 w-3.5" />
                    Sign Out
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        <main
          className={`min-w-0 flex-1 px-3.5 py-4 transition-all delay-75 duration-700 ease-[cubic-bezier(0.22,1,0.36,1)] sm:px-6 sm:py-5 lg:px-8 lg:py-6 ${
            revealed ? 'translate-y-0 opacity-100' : 'translate-y-4 opacity-0'
          }`}
        >
          {children}
        </main>
      </div>
    </div>
  )
}
