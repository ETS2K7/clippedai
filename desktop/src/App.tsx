import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RefreshCw } from "lucide-react";
import type {
  ActiveView,
  DesktopBackendInfo,
  JobItem,
  LibraryProject,
  LiveSessionCreatePayload,
  LiveWatchSession,
  SocialStatusResponse,
  SystemStatus,
  ToastMessage,
} from "./types";
import {
  deleteLiveSession,
  deleteProject,
  fetchHealth,
  fetchJobs,
  fetchLibrary,
  fetchLiveSessions,
  fetchSocialStatus,
  fetchSystemStatus,
  fetchTask,
  resetLiveFacecam,
  setApiBaseUrl,
  startLiveSession,
  stopLiveSession,
  subscribeTaskProgress,
  triggerManualLiveClip,
} from "./lib/api";
import {
  copyText,
  getDesktopBackendInfo,
  getPlatformLabel,
  isTauriRuntime,
  restartDesktopBackend,
  revealInFolder,
} from "./lib/desktop";
import { Sidebar } from "./components/Sidebar";
import { LibraryView } from "./components/LibraryView";
import { ClipStudioView } from "./components/ClipStudioView";
import { NewJobView } from "./components/NewJobView";
import { QueueView } from "./components/QueueView";
import { LiveWatchView } from "./components/LiveWatchView";
import { SettingsDialog, type SettingsTab } from "./components/SettingsDialog";
import { ConfirmDialog } from "./components/ConfirmDialog";
import { ToastRegion } from "./components/ToastRegion";

export function App() {
  const [activeView, setActiveView] = useState<ActiveView>("library");
  const [selectedSlug, setSelectedSlug] = useState<string | null>(null);

  const [engineState, setEngineState] = useState<"connecting" | "ready" | "error">(
    "connecting"
  );
  const [backendInfo, setBackendInfo] = useState<DesktopBackendInfo | null>(null);
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [socialStatus, setSocialStatus] = useState<SocialStatusResponse | null>(null);
  const [projects, setProjects] = useState<LibraryProject[]>([]);
  const [clipsDir, setClipsDir] = useState<string | undefined>(undefined);
  const [loadingLibrary, setLoadingLibrary] = useState(true);
  const [jobs, setJobs] = useState<JobItem[]>([]);
  const [liveSessions, setLiveSessions] = useState<LiveWatchSession[]>([]);
  const liveClipCountsRef = useRef<Map<string, number>>(new Map());

  const [fileManagerLabel, setFileManagerLabel] = useState("Folder");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState<SettingsTab>("engine");
  const [publishModalOpen, setPublishModalOpen] = useState(false);
  const [projectToDelete, setProjectToDelete] = useState<LibraryProject | null>(
    null
  );
  const [deletingProject, setDeletingProject] = useState(false);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const activeStreamsRef = useRef<Map<string, () => void>>(new Map());

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const notify = useCallback(
    (text: string, tone: "default" | "success" | "error" = "default") => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev.slice(-3), { id, text, tone }]);
      window.setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 4200);
    },
    []
  );

  const refreshLibrary = useCallback(async () => {
    try {
      setLoadingLibrary(true);
      const data = await fetchLibrary();
      setProjects(data.projects);
      setClipsDir(data.clips_dir);
    } catch {
      // handled by engineState banner if offline
    } finally {
      setLoadingLibrary(false);
    }
  }, []);

  const refreshJobs = useCallback(async () => {
    try {
      const data = await fetchJobs();
      setJobs(data.jobs);
    } catch {
      // ignore if offline
    }
  }, []);

  const refreshSocialStatus = useCallback(async () => {
    try {
      const data = await fetchSocialStatus();
      setSocialStatus(data);
    } catch {
      // ignore if offline
    }
  }, []);

  const refreshLiveSessions = useCallback(async () => {
    try {
      const data = await fetchLiveSessions();
      const next = data.sessions;
      let newClipDetected = false;
      for (const s of next) {
        const prevCount = liveClipCountsRef.current.get(s.session_id);
        if (prevCount !== undefined && s.clips_count > prevCount) {
          newClipDetected = true;
          const newest = s.clips[0];
          notify(
            newest
              ? `Live clip saved: "${newest.title}" (${newest.virality_score}/100)`
              : `New live clip saved from @${s.channel}`,
            "success"
          );
        }
        liveClipCountsRef.current.set(s.session_id, s.clips_count);
      }
      setLiveSessions(next);
      if (newClipDetected) {
        void refreshLibrary();
      }
    } catch {
      // ignore transient errors
    }
  }, [notify, refreshLibrary]);

  const attachJobStream = useCallback(
    (taskId: string) => {
      if (activeStreamsRef.current.has(taskId)) return;

      const unsubscribe = subscribeTaskProgress(
        taskId,
        (event) => {
          setJobs((prev) =>
            prev.map((j) => {
              if (j.task_id !== taskId) return j;
              const nextStatus =
                event.stage === "completed"
                  ? "completed"
                  : event.stage === "error"
                    ? "failed"
                    : "processing";
              const nextLog = {
                timestamp: new Date().toISOString(),
                stage: event.stage,
                message: event.message,
                percent: event.percent,
              };
              return {
                ...j,
                status: nextStatus,
                stage: event.stage,
                message: event.message,
                percent: event.percent,
                project_slug: event.project_slug ?? j.project_slug,
                logs: [...(j.logs ?? []).slice(-199), nextLog],
              };
            })
          );

          if (event.stage === "completed") {
            void refreshLibrary();
            void fetchTask(taskId).then((full) => {
              setJobs((prev) =>
                prev.map((j) => (j.task_id === taskId ? full : j))
              );
            });
            notify("Clips rendered and added to Library.", "success");
          } else if (event.stage === "error") {
            void fetchTask(taskId).then((full) => {
              setJobs((prev) =>
                prev.map((j) => (j.task_id === taskId ? full : j))
              );
            });
            notify("Processing job failed. Check Queue logs for details.", "error");
          }
        },
        () => {
          activeStreamsRef.current.delete(taskId);
        }
      );

      activeStreamsRef.current.set(taskId, unsubscribe);
    },
    [notify, refreshLibrary]
  );

  const connectToEngine = useCallback(async () => {
    setEngineState("connecting");
    const info = await getDesktopBackendInfo();
    if (info) {
      setBackendInfo(info);
      setApiBaseUrl(info.url);
    }

    const maxAttempts = isTauriRuntime() ? 24 : 5;
    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      try {
        await fetchHealth();
        const [statusData, socialData, libData, jobsData, liveData] = await Promise.all([
          fetchSystemStatus(),
          fetchSocialStatus().catch(() => null),
          fetchLibrary(),
          fetchJobs(),
          fetchLiveSessions().catch(() => ({ sessions: [] })),
        ]);
        setSystemStatus(statusData);
        if (socialData) setSocialStatus(socialData);
        setProjects(libData.projects);
        setClipsDir(libData.clips_dir);
        setJobs(jobsData.jobs);
        setLiveSessions(liveData.sessions);
        for (const s of liveData.sessions) {
          liveClipCountsRef.current.set(s.session_id, s.clips_count);
        }
        setEngineState("ready");
        setLoadingLibrary(false);

        for (const job of jobsData.jobs) {
          if (job.status === "queued" || job.status === "processing") {
            attachJobStream(job.task_id);
          }
        }
        return;
      } catch {
        await new Promise((resolve) => window.setTimeout(resolve, 450));
      }
    }

    const latestInfo = await getDesktopBackendInfo();
    if (latestInfo) setBackendInfo(latestInfo);
    setEngineState("error");
    setLoadingLibrary(false);
  }, [attachJobStream]);

  useEffect(() => {
    void getPlatformLabel().then(setFileManagerLabel);
    void connectToEngine();

    const onWindowFocus = () => {
      void refreshSocialStatus();
    };
    window.addEventListener("focus", onWindowFocus);

    const streams = activeStreamsRef.current;
    return () => {
      window.removeEventListener("focus", onWindowFocus);
      for (const unsub of streams.values()) {
        unsub();
      }
      streams.clear();
    };
  }, [connectToEngine, refreshSocialStatus]);

  useEffect(() => {
    const hasActiveJob = jobs.some(
      (j) => j.status === "queued" || j.status === "processing"
    );
    if (!hasActiveJob || engineState !== "ready") return;

    const timer = window.setInterval(async () => {
      try {
        const data = await fetchJobs();
        setJobs(data.jobs);
        const stillActive = data.jobs.some(
          (j) => j.status === "queued" || j.status === "processing"
        );
        if (!stillActive) {
          await refreshLibrary();
        }
      } catch {
        // ignore transient poll errors
      }
    }, 4000);

    return () => window.clearInterval(timer);
  }, [jobs, engineState, refreshLibrary]);

  const liveActiveCount = useMemo(
    () =>
      liveSessions.filter(
        (s) => s.status === "watching" || s.status === "clipping"
      ).length,
    [liveSessions]
  );

  useEffect(() => {
    if (engineState !== "ready") return;
    if (activeView !== "live" && liveActiveCount === 0) return;

    void refreshLiveSessions();
    const timer = window.setInterval(() => {
      void refreshLiveSessions();
    }, 2000);
    return () => window.clearInterval(timer);
  }, [activeView, liveActiveCount, engineState, refreshLiveSessions]);

  const handleStartLiveSession = useCallback(
    async (payload: LiveSessionCreatePayload) => {
      const res = await startLiveSession(payload);
      liveClipCountsRef.current.set(res.session.session_id, res.session.clips_count);
      await refreshLiveSessions();
      notify(
        res.session.auto_publish
          ? `Watching @${res.session.channel} live (auto-publish on).`
          : `Watching @${res.session.channel} live.`,
        "success"
      );
    },
    [notify, refreshLiveSessions]
  );

  const handleStopLiveSession = useCallback(
    async (sessionId: string) => {
      await stopLiveSession(sessionId);
      await refreshLiveSessions();
      notify("Stopped Live Watch session.");
    },
    [notify, refreshLiveSessions]
  );

  const handleManualLiveClip = useCallback(
    async (sessionId: string) => {
      try {
        await triggerManualLiveClip(sessionId);
        await refreshLiveSessions();
        notify("Slicing & rendering last 50s...", "success");
      } catch (err) {
        notify(err instanceof Error ? err.message : "Could not trigger clip.", "error");
      }
    },
    [notify, refreshLiveSessions]
  );

  const handleResetLiveFacecam = useCallback(
    async (sessionId: string) => {
      await resetLiveFacecam(sessionId);
      await refreshLiveSessions();
      notify("Facecam lock reset; will re-detect on next clip.");
    },
    [notify, refreshLiveSessions]
  );

  const handleDeleteLiveSession = useCallback(
    async (sessionId: string) => {
      await deleteLiveSession(sessionId);
      liveClipCountsRef.current.delete(sessionId);
      await refreshLiveSessions();
    },
    [refreshLiveSessions]
  );

  const handleRestartBackend = useCallback(async () => {
    const restarted = await restartDesktopBackend();
    if (restarted) {
      setBackendInfo(restarted);
      setApiBaseUrl(restarted.url);
    }
    await connectToEngine();
  }, [connectToEngine]);

  const handleSelectProject = useCallback((slug: string) => {
    setSelectedSlug(slug);
    setActiveView("studio");
  }, []);

  const handleRevealPath = useCallback(
    async (targetPath: string) => {
      try {
        const opened = await revealInFolder(targetPath);
        if (!opened) {
          await copyText(targetPath);
          notify(`Path copied: ${targetPath}`);
        }
      } catch (err) {
        notify(
          err instanceof Error ? err.message : "Could not reveal path.",
          "error"
        );
      }
    },
    [notify]
  );

  const handleCopy = useCallback(
    async (text: string, label: string) => {
      const ok = await copyText(text);
      if (ok) {
        notify(`${label} copied to clipboard.`, "success");
      } else {
        notify(`Could not copy ${label.toLowerCase()}.`, "error");
      }
    },
    [notify]
  );

  const handleJobCreated = useCallback(
    async (taskId: string) => {
      setActiveView("queue");
      await refreshJobs();
      attachJobStream(taskId);
      notify("Job added to processing queue.", "success");
    },
    [attachJobStream, notify, refreshJobs]
  );

  const handleConfirmDelete = useCallback(async () => {
    if (!projectToDelete) return;
    const target = projectToDelete;
    setDeletingProject(true);
    try {
      await deleteProject(target.slug);
      setProjects((prev) => prev.filter((p) => p.slug !== target.slug));
      if (selectedSlug === target.slug) {
        setSelectedSlug(null);
        setActiveView("library");
      }
      notify(`Deleted "${target.title}".`);
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Failed to delete project.",
        "error"
      );
    } finally {
      setDeletingProject(false);
      setProjectToDelete(null);
    }
  }, [notify, projectToDelete, selectedSlug]);

  const selectedProject = useMemo(
    () => projects.find((p) => p.slug === selectedSlug) ?? null,
    [projects, selectedSlug]
  );

  const openSettings = useCallback(
    (tab: SettingsTab = "engine") => {
      setSettingsTab(tab);
      setSettingsOpen(true);
      void refreshSocialStatus();
    },
    [refreshSocialStatus]
  );

  const handlePublishModalChange = useCallback(
    (isOpen: boolean) => {
      setPublishModalOpen(isOpen);
      if (isOpen) {
        void refreshSocialStatus();
      }
    },
    [refreshSocialStatus]
  );

  const hasOpenModal = settingsOpen || publishModalOpen || projectToDelete !== null;

  return (
    <div className="app-shell">
      <Sidebar
        activeView={activeView}
        selectedSlug={selectedSlug}
        projects={projects}
        jobs={jobs}
        liveActiveCount={liveActiveCount}
        engineState={engineState}
        accelerator={systemStatus?.accelerator}
        onNavigate={(view) => setActiveView(view)}
        onSelectProject={handleSelectProject}
        onOpenSettings={() => openSettings("engine")}
      />

      <main className="main-pane">
        {engineState === "error" && (
          <div className="inline-banner error" role="alert">
            <span>
              {backendInfo?.last_error ||
                "Could not connect to the ClippedAI engine on http://127.0.0.1:8000."}
            </span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => void (isTauriRuntime() ? handleRestartBackend() : connectToEngine())}
            >
              <RefreshCw size={13} />
              <span>Retry connection</span>
            </button>
          </div>
        )}

        {activeView === "library" && (
          <LibraryView
            projects={projects}
            loading={loadingLibrary}
            clipsDir={clipsDir}
            fileManagerLabel={fileManagerLabel}
            onSelectProject={handleSelectProject}
            onNewJob={() => setActiveView("new-job")}
            onRefresh={() => void refreshLibrary()}
            onRevealPath={(path) => void handleRevealPath(path)}
            onRequestDelete={(proj) => setProjectToDelete(proj)}
          />
        )}

        {activeView === "studio" && selectedProject && (
          <ClipStudioView
            project={selectedProject}
            socialStatus={socialStatus}
            fileManagerLabel={fileManagerLabel}
            onBack={() => setActiveView("library")}
            onRevealPath={(path) => void handleRevealPath(path)}
            onCopy={handleCopy}
            onRequestDelete={(proj) => setProjectToDelete(proj)}
            onOpenSocialSettings={() => openSettings("social")}
            onNotify={notify}
            onPublishModalChange={handlePublishModalChange}
          />
        )}

        {activeView === "studio" && !selectedProject && (
          <LibraryView
            projects={projects}
            loading={loadingLibrary}
            clipsDir={clipsDir}
            fileManagerLabel={fileManagerLabel}
            onSelectProject={handleSelectProject}
            onNewJob={() => setActiveView("new-job")}
            onRefresh={() => void refreshLibrary()}
            onRevealPath={(path) => void handleRevealPath(path)}
            onRequestDelete={(proj) => setProjectToDelete(proj)}
          />
        )}

        {activeView === "new-job" && (
          <NewJobView
            systemStatus={systemStatus}
            socialStatus={socialStatus}
            engineReady={engineState === "ready"}
            onJobCreated={(id) => void handleJobCreated(id)}
            onOpenSettings={() => openSettings("engine")}
            onOpenSocialSettings={() => openSettings("social")}
          />
        )}

        {activeView === "queue" && (
          <QueueView
            jobs={jobs}
            onNewJob={() => setActiveView("new-job")}
            onOpenProject={handleSelectProject}
          />
        )}

        {activeView === "live" && (
          <LiveWatchView
            sessions={liveSessions}
            engineReady={engineState === "ready"}
            socialStatus={socialStatus}
            onOpenSocialSettings={() => {
              setSettingsTab("social");
              setSettingsOpen(true);
            }}
            onStartSession={handleStartLiveSession}
            onStopSession={handleStopLiveSession}
            onManualClip={handleManualLiveClip}
            onResetFacecam={handleResetLiveFacecam}
            onDeleteSession={handleDeleteLiveSession}
            onOpenProject={handleSelectProject}
          />
        )}
      </main>

      <SettingsDialog
        open={settingsOpen}
        initialTab={settingsTab}
        systemStatus={systemStatus}
        socialStatus={socialStatus}
        backendInfo={backendInfo}
        onClose={() => setSettingsOpen(false)}
        onStatusUpdated={setSystemStatus}
        onSocialUpdated={setSocialStatus}
        onRestartBackend={handleRestartBackend}
        onNotify={notify}
      />

      <ConfirmDialog
        open={projectToDelete !== null}
        title="Delete project?"
        description={
          projectToDelete
            ? `This permanently removes "${projectToDelete.title}" and all ${projectToDelete.clip_count} rendered clip files from your clips folder.`
            : ""
        }
        confirmLabel="Delete project"
        destructive
        busy={deletingProject}
        onConfirm={() => void handleConfirmDelete()}
        onCancel={() => setProjectToDelete(null)}
      />

      <ToastRegion
        toasts={toasts}
        onDismiss={dismissToast}
        suppress={hasOpenModal}
      />
    </div>
  );
}

export default App;
