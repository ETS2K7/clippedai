import {
  Activity,
  Film,
  Plus,
  Radio,
  Settings,
} from "lucide-react";
import logoImg from "../assets/clippedai-logo.png";
import type { ActiveView, JobItem, LibraryProject } from "../types";

interface SidebarProps {
  activeView: ActiveView;
  selectedSlug: string | null;
  projects: LibraryProject[];
  jobs: JobItem[];
  liveActiveCount?: number;
  engineState: "ready" | "connecting" | "error";
  accelerator?: string;
  onNavigate: (view: ActiveView) => void;
  onSelectProject: (slug: string) => void;
  onOpenSettings: () => void;
}

export function Sidebar({
  activeView,
  selectedSlug,
  projects,
  jobs,
  liveActiveCount = 0,
  engineState,
  accelerator,
  onNavigate,
  onSelectProject,
  onOpenSettings,
}: SidebarProps) {
  const activeJobsCount = jobs.filter(
    (j) => j.status === "queued" || j.status === "processing"
  ).length;

  const engineLabel =
    engineState === "ready"
      ? "Engine ready"
      : engineState === "connecting"
        ? "Starting engine..."
        : "Engine offline";

  return (
    <aside className="sidebar" aria-label="Main navigation">
      <div className="sidebar-brand">
        <div className="brand-lockup">
          <img
            src={logoImg}
            alt="ClippedAI"
            className="brand-mark-img"
            width={28}
            height={28}
          />
          <span className="brand-name">ClippedAI</span>
        </div>
      </div>

      <button
        type="button"
        className="sidebar-primary-action"
        onClick={() => onNavigate("new-job")}
      >
        <Plus size={16} strokeWidth={2.3} />
        <span>New clip</span>
      </button>

      <nav className="sidebar-nav" aria-label="Workspace sections">
        <button
          type="button"
          className={`nav-item${activeView === "library" ? " active" : ""}`}
          onClick={() => onNavigate("library")}
        >
          <span className="nav-item-left">
            <Film size={15} />
            <span>Library</span>
          </span>
          <span className="nav-count">{projects.length}</span>
        </button>

        <button
          type="button"
          className={`nav-item${activeView === "live" ? " active" : ""}`}
          onClick={() => onNavigate("live")}
        >
          <span className="nav-item-left">
            <Radio size={15} />
            <span>Live Watch</span>
          </span>
          {liveActiveCount > 0 && (
            <span className="nav-count live">{liveActiveCount} live</span>
          )}
        </button>

        <button
          type="button"
          className={`nav-item${activeView === "queue" ? " active" : ""}`}
          onClick={() => onNavigate("queue")}
        >
          <span className="nav-item-left">
            <Activity size={15} />
            <span>Queue</span>
          </span>
          {activeJobsCount > 0 ? (
            <span className="nav-count live">{activeJobsCount} active</span>
          ) : (
            <span className="nav-count">{jobs.length}</span>
          )}
        </button>
      </nav>

      <div className="sidebar-section-header">Projects</div>
      <div className="sidebar-projects scroller">
        {projects.length === 0 ? (
          <div
            style={{
              padding: "8px 10px",
              fontSize: "12.5px",
              color: "var(--text-faint)",
            }}
          >
            No clips generated yet
          </div>
        ) : (
          projects.map((project) => {
            const isSelected =
              activeView === "studio" && selectedSlug === project.slug;
            return (
              <button
                key={project.slug}
                type="button"
                className={`sidebar-project-item${isSelected ? " active" : ""}`}
                onClick={() => onSelectProject(project.slug)}
                title={project.title}
              >
                <span className="sidebar-project-title">{project.title}</span>
                <span className="sidebar-project-count">
                  {project.clip_count}
                </span>
              </button>
            );
          })
        )}
      </div>

      <div className="sidebar-footer">
        <button
          type="button"
          className="engine-pill"
          onClick={onOpenSettings}
          title={accelerator ? `Engine (${accelerator})` : "Engine & API settings"}
        >
          <span className="engine-pill-left">
            <span className={`status-dot ${engineState}`} aria-hidden="true" />
            <span>{engineLabel}</span>
          </span>
          <Settings size={14} color="var(--text-muted)" />
        </button>
      </div>
    </aside>
  );
}
