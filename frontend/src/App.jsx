import { useState } from "react";
import { Sidebar, StatusBar } from "./components/Shell.jsx";
import { EditorProvider } from "./components/editor.jsx";
import { useApp } from "./store.jsx";
import { AnalyticsPage, ImagePage, LivePage, OverviewPage, SettingsPage, VideoPage, ZonesPage } from "./pages/Pages.jsx";

export default function App() {
  const [page, setPage] = useState("overview");
  const { offline } = useApp();
  const pages = {
    overview: OverviewPage, live: LivePage, video: VideoPage, image: ImagePage,
    analytics: AnalyticsPage, zones: ZonesPage, settings: SettingsPage,
  };
  const Page = pages[page];
  return (
    <EditorProvider>
      <div className="flex h-full">
        <Sidebar page={page} go={setPage} />
        <div className="flex min-w-0 flex-1 flex-col">
          <StatusBar />
          {offline ? (
            <div className="border-b border-alert/40 bg-[#2a1517] px-4 py-2 text-sm text-[#ffb3b3]">
              Can’t reach the backend. Start it with <code>python run_backend.py</code> and keep this page open — it reconnects automatically.
            </div>
          ) : null}
          <main className="flex-1 overflow-auto p-5"><Page go={setPage} /></main>
        </div>
      </div>
    </EditorProvider>
  );
}
