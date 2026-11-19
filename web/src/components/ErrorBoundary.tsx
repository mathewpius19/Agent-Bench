import { Component, type ReactNode } from "react";
import { ErrorNote } from "./ui";

/** Catches a render error in one page, shows it, and recovers on navigation. */
export class ErrorBoundary extends Component<{ resetKey: string; children: ReactNode }, { error: Error | null }> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidUpdate(previous: { resetKey: string }) {
    if (previous.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null });
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <ErrorNote>
        This view hit an error and was stopped: <span className="font-mono">{this.state.error.message}</span>. Switch tabs
        or reload to continue.
      </ErrorNote>
    );
  }
}
