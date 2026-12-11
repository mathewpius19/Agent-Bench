import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { HashRouter, Route, Routes, useLocation } from "react-router";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { Layout } from "./components/Layout";
import "./index.css";
import { Guide } from "./pages/Guide";
import { Ledger } from "./pages/Ledger";
import { Runner } from "./pages/Runner";
import { Traces } from "./pages/Traces";

function Pages() {
  const location = useLocation();
  return (
    <>
      {/* The Runner stays mounted on every tab, only hidden, so a conversation and a
          running task survive switching to Traces or the guide and back. */}
      <div hidden={location.pathname !== "/"}>
        <ErrorBoundary resetKey={location.pathname}>
          <Runner />
        </ErrorBoundary>
      </div>
      <ErrorBoundary resetKey={location.pathname}>
        <Routes>
          <Route path="/" element={null} />
          <Route path="/traces" element={<Traces />} />
          <Route path="/traces/:traceId" element={<Traces />} />
          <Route path="/ledger" element={<Ledger />} />
          <Route path="/guide" element={<Guide />} />
        </Routes>
      </ErrorBoundary>
    </>
  );
}

// Hash routing: FastAPI serves one static index.html, so no server-side fallback is needed.
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <HashRouter>
      <Layout>
        <Pages />
      </Layout>
    </HashRouter>
  </StrictMode>,
);
