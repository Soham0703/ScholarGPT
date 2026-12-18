import { Suspense, lazy } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Loader2 } from "lucide-react";

import { AppShell } from "./components/layout/AppShell";
import { WorkspaceProvider } from "./context/WorkspaceContext";

const DashboardPage = lazy(() =>
  import("./pages/DashboardPage").then((m) => ({ default: m.DashboardPage }))
);
const LibraryPage = lazy(() =>
  import("./pages/LibraryPage").then((m) => ({ default: m.LibraryPage }))
);
const ResearchChatPage = lazy(() =>
  import("./pages/ResearchChatPage").then((m) => ({ default: m.ResearchChatPage }))
);
const ComparePage = lazy(() =>
  import("./pages/ComparePage").then((m) => ({ default: m.ComparePage }))
);
const ContradictionsPage = lazy(() =>
  import("./pages/ContradictionsPage").then((m) => ({ default: m.ContradictionsPage }))
);
const KnowledgeGraphPage = lazy(() =>
  import("./pages/KnowledgeGraphPage").then((m) => ({ default: m.KnowledgeGraphPage }))
);
const EvaluationLabPage = lazy(() =>
  import("./pages/EvaluationLabPage").then((m) => ({ default: m.EvaluationLabPage }))
);

function RouteLoadingFallback() {
  return (
    <div className="flex min-h-[40vh] items-center justify-center gap-2.5 text-xs text-slate-400">
      <Loader2 className="h-4 w-4 animate-spin text-[#38BDF8]" />
      <span>Loading research workspace module...</span>
    </div>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <WorkspaceProvider>
        <Suspense fallback={<RouteLoadingFallback />}>
          <Routes>
            <Route path="/" element={<AppShell />}>
              <Route index element={<DashboardPage />} />
              <Route path="library" element={<LibraryPage />} />
              <Route path="chat" element={<ResearchChatPage />} />
              <Route path="compare" element={<ComparePage />} />
              <Route path="contradictions" element={<ContradictionsPage />} />
              <Route path="graph" element={<KnowledgeGraphPage />} />
              <Route path="eval" element={<EvaluationLabPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </Suspense>
      </WorkspaceProvider>
    </BrowserRouter>
  );
}

export default App;
