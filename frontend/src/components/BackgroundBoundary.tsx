import { Component, type ReactNode } from 'react'

// If WebGL is unavailable, keep the plain CSS gradient instead of a blank page.
export default class BackgroundBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  render() {
    return this.state.failed ? null : this.props.children
  }
}
