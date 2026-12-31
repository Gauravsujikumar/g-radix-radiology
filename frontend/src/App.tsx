import { useEffect, useState } from 'react'
import { FilePlus2 } from 'lucide-react'
import { api, clearSession, getStoredDoctor, getStoredToken, storeSession } from './api'
import { Layout, type RouteKey } from './components/Layout'
import { SplashLoader } from './components/SplashLoader'
import { AnalysisPage } from './pages/AnalysisPage'
import { DashboardPage } from './pages/DashboardPage'
import { LoginPage } from './pages/LoginPage'
import { ModelMetricsPage } from './pages/ModelMetricsPage'
import { NewExaminationPage } from './pages/NewExaminationPage'
import { PatientRecordsPage } from './pages/PatientRecordsPage'
import { RegisterPatientPage } from './pages/RegisterPatientPage'
import type { Doctor, Examination } from './types'

const HEADER_META: Record<RouteKey, { title: string; subtitle: string }> = {
  dashboard: {
    title: 'Dashboard',
    subtitle: 'AI-powered chest X-ray analysis & recent reports',
  },
  examine: {
    title: 'Analyze Scan',
    subtitle: 'Upload a chest X-ray and optional PDF/TXT report for independent AI analysis',
  },
  patients: {
    title: 'Patient Reports & History',
    subtitle: 'Search synthetic patients and inspect previous examinations',
  },
  register: {
    title: 'Add Patient',
    subtitle: 'Create a synthetic patient profile for academic demonstration',
  },
  metrics: {
    title: 'Model Performance',
    subtitle: 'Live Stage 4/5 metrics across 444 held-out IU X-Ray test studies',
  },
  analysis: {
    title: 'AI Analysis & Findings',
    subtitle: 'Concept-grounded image findings, report comparison, and draft PDF export',
  },
}

export function App() {
  const [doctor, setDoctor] = useState<Doctor | null>(() =>
    getStoredToken() ? getStoredDoctor() : null
  )
  const [route, setRoute] = useState<RouteKey>('dashboard')
  const [selectedExamUid, setSelectedExamUid] = useState<string | null>(null)
  const [examOriginRoute, setExamOriginRoute] = useState<RouteKey>('dashboard')
  const [preselectedPatientId, setPreselectedPatientId] = useState<string | undefined>(undefined)
  const [preselectedXrayFile, setPreselectedXrayFile] = useState<File | null>(null)
  const [preselectedDemoId, setPreselectedDemoId] = useState<string | undefined>(undefined)
  const [patientSearchQuery, setPatientSearchQuery] = useState<string>('')
  // Timing rules (single clean G-RADIX splash everywhere):
  // - Slow (2600ms) on login-page refresh & logout
  // - Fast (500ms) on page refresh after login
  // - Snappy (800ms) on sign-in transition
  const [splashKey, setSplashKey] = useState<number>(1)
  const [splashDuration, setSplashDuration] = useState<number>(() =>
    getStoredToken() && getStoredDoctor() ? 500 : 2600
  )
  const [splashActive, setSplashActive] = useState<boolean>(true)
  const [loginRevealed, setLoginRevealed] = useState<boolean>(false)
  const [workspaceRevealed, setWorkspaceRevealed] = useState<boolean>(false)
  const [siteStuck, setSiteStuck] = useState<boolean>(() => !navigator.onLine)

  const triggerSplashTransition = (durationMs = 1450) => {
    setSplashDuration(durationMs)
    setLoginRevealed(false)
    setWorkspaceRevealed(false)
    setSplashActive(true)
    setSplashKey((k) => k + 1)
  }

  useEffect(() => {
    const token = getStoredToken()
    if (!token) return
    api
      .me()
      .then((fresh) => {
        storeSession(token, fresh)
        setDoctor(fresh)
      })
      .catch(() => {
        // 401 handler already clears session & triggers unauthorized flow
      })
  }, [])

  useEffect(() => {
    const onUnauthorized = () => {
      setDoctor(null)
      setRoute('dashboard')
      triggerSplashTransition(2600)
    }
    const onNetworkState = (ev: Event) => {
      const custom = ev as CustomEvent<{ stuck?: boolean }>
      setSiteStuck(Boolean(custom.detail?.stuck))
    }
    const onOffline = () => setSiteStuck(true)
    const onOnline = () => setSiteStuck(false)

    window.addEventListener('clear:unauthorized', onUnauthorized)
    window.addEventListener('gradix:network-state', onNetworkState)
    window.addEventListener('offline', onOffline)
    window.addEventListener('online', onOnline)
    return () => {
      window.removeEventListener('clear:unauthorized', onUnauthorized)
      window.removeEventListener('gradix:network-state', onNetworkState)
      window.removeEventListener('offline', onOffline)
      window.removeEventListener('online', onOnline)
    }
  }, [])

  const handleLogout = async () => {
    triggerSplashTransition(2600)
    try {
      await api.logout()
    } catch {
      // ignore if session already gone
    }
    clearSession()
    setDoctor(null)
    setRoute('dashboard')
  }

  const openExam = (examUid: string, origin: RouteKey = route) => {
    if (origin !== 'analysis') setExamOriginRoute(origin)
    setSelectedExamUid(examUid)
    setRoute('analysis')
  }

  const handleAnalysisComplete = (exam: Examination) => {
    setExamOriginRoute('examine')
    setSelectedExamUid(exam.exam_uid)
    setRoute('analysis')
  }

  const meta = HEADER_META[route]

  return (
    <>
      {siteStuck ? (
        <SplashLoader persistent />
      ) : splashActive ? (
        <SplashLoader
          key={splashKey}
          minDurationMs={splashDuration}
          onFadeStart={() => {
            setLoginRevealed(true)
            setWorkspaceRevealed(true)
          }}
          onDone={() => {
            setLoginRevealed(true)
            setWorkspaceRevealed(true)
            setSplashActive(false)
          }}
        />
      ) : null}

      {!doctor ? (
        <LoginPage
          revealed={loginRevealed && !siteStuck}
          onSuccess={(d) => {
            triggerSplashTransition(800)
            setDoctor(d)
            setRoute('dashboard')
          }}
        />
      ) : (
        <Layout
          revealed={workspaceRevealed && !siteStuck}
          doctor={doctor}
          activeRoute={route}
          onNavigate={(r) => {
            if (r !== 'examine') {
              setPreselectedPatientId(undefined)
              setPreselectedXrayFile(null)
              setPreselectedDemoId(undefined)
            }
            setRoute(r)
          }}
          onSearchSubmit={(q) => {
            setPatientSearchQuery(q)
            setRoute('patients')
          }}
          onLogout={handleLogout}
          pageTitle={meta.title}
          pageSubtitle={meta.subtitle}
          headerRight={
            route !== 'examine' && route !== 'dashboard' ? (
              <button
                type="button"
                onClick={() => {
                  setPreselectedPatientId(undefined)
                  setPreselectedXrayFile(null)
                  setPreselectedDemoId(undefined)
                  setRoute('examine')
                }}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#065e2e] px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-[#087439]"
              >
                <FilePlus2 className="h-3.5 w-3.5" />
                Analyze Scan
              </button>
            ) : null
          }
        >
          {route === 'dashboard' && (
            <DashboardPage
              doctor={doctor}
              onNewExam={() => {
                setPreselectedXrayFile(null)
                setPreselectedDemoId(undefined)
                setRoute('examine')
              }}
              onPickFileForExam={(file) => {
                setPreselectedDemoId(undefined)
                setPreselectedXrayFile(file)
                setRoute('examine')
              }}
              onRegisterPatient={() => setRoute('register')}
              onOpenExam={openExam}
              onOpenPatients={() => setRoute('patients')}
            />
          )}
          {route === 'register' && (
            <RegisterPatientPage
              onRegistered={(pid) => {
                setPreselectedPatientId(pid)
                setRoute('examine')
              }}
            />
          )}
          {route === 'patients' && (
            <PatientRecordsPage
              initialQuery={patientSearchQuery}
              onOpenExam={openExam}
              onStartExamForPatient={(pid) => {
                setPreselectedPatientId(pid)
                setRoute('examine')
              }}
            />
          )}
          {route === 'examine' && (
            <NewExaminationPage
              initialPatientId={preselectedPatientId}
              initialXrayFile={preselectedXrayFile}
              initialDemoStudyId={preselectedDemoId}
              onAnalysisComplete={handleAnalysisComplete}
              onGoRegister={() => setRoute('register')}
            />
          )}
          {route === 'analysis' && selectedExamUid && (
            <AnalysisPage
              examUid={selectedExamUid}
              originLabel={
                examOriginRoute === 'patients'
                  ? 'Reports'
                  : examOriginRoute === 'examine'
                    ? 'Analyze Scan'
                    : 'Dashboard'
              }
              onBack={() => setRoute(examOriginRoute)}
            />
          )}
          {route === 'metrics' && <ModelMetricsPage />}
        </Layout>
      )}
    </>
  )
}

export default App
