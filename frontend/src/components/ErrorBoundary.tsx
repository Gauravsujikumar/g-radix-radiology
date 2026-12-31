import { Component, type ErrorInfo, type ReactNode } from 'react'
import { SplashLoader } from './SplashLoader'

interface Props {
  children: ReactNode
}

interface State {
  hasError: boolean
}

/**
 * Keeps the application cleanly inside the full-screen G-RADIX refresh state
 * whenever an unexpected React rendering error occurs, avoiding broken/white screens.
 */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false }

  static getDerivedStateFromError(): State {
    return { hasError: true }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[G-RADIX ErrorBoundary]', error, info)
  }

  render() {
    if (this.state.hasError) {
      return <SplashLoader persistent />
    }
    return this.props.children
  }
}
