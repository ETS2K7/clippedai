import { useMemo, useState } from "react";
import {
  Film,
  FolderOpen,
  Plus,
  RefreshCw,
  Search,
  Trash2,
} from "lucide-react";
import type { LibraryProject } from "../types";
import { resolveMediaUrl } from "../lib/api";
import { formatBytes, formatRelativeDate } from "../lib/format";

interface LibraryViewProps {
  projects: LibraryProject[];
  loading: boolean;
  clipsDir?: string;
  fileManagerLabel: string;
  onSelectProject: (slug: string) => void;
  onNewJob: () => void;
  onRefresh: () => void;
  onRevealPath: (path: string) => void;
  onRequestDelete: (project: LibraryProject) => void;
}

export function LibraryView({
  projects,
  loading,
  clipsDir,
  fileManagerLabel,
  onSelectProject,
  onNewJob,
  onRefresh,
  onRevealPath,
  onRequestDelete,
}: LibraryViewProps) {
  const [query, setQuery] = useState("");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return projects;
    return projects.filter((p) => {
      if (p.title.toLowerCase().includes(q) || p.slug.toLowerCase().includes(q)) {
        return true;
      }
      return p.clips.some((c) => c.title.toLowerCase().includes(q));
    });
  }, [projects, query]);

  return (
    <>
      <header className="workspace-header">
        <div className="header-left">
          <h1 className="header-title">Library</h1>
          <span className="header-subtitle">
            {projects.length} {projects.length === 1 ? "project" : "projects"}
          </span>
        </div>

        <div className="header-actions">
          <label className="search-field">
            <Search size={14} color="var(--text-muted)" aria-hidden="true" />
            <input
              type="search"
              placeholder="Search projects or clips"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search projects or clips"
            />
          </label>

          {clipsDir && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => onRevealPath(clipsDir)}
              title={`Open clips folder in ${fileManagerLabel}`}
            >
              <FolderOpen size={14} />
              <span>Clips folder</span>
            </button>
          )}

          <button
            type="button"
            className="btn btn-secondary btn-icon"
            onClick={onRefresh}
            aria-label="Refresh library"
            title="Refresh library"
          >
            <RefreshCw size={14} />
          </button>
        </div>
      </header>

      <div className="workspace-body scroller">
        {loading && projects.length === 0 ? (
          <div className="empty-state">
            <div className="empty-state-icon">
              <Film size={20} />
            </div>
            <h3>Loading your clips</h3>
            <p>Scanning your local ClippedAI workspace for rendered videos and distribution assets.</p>
          </div>
        ) : filtered.length === 0 ? (
          <div className="empty-state">
            <div className="empty-state-icon">
              <Film size={20} />
            </div>
            <h3>{query ? "No matching projects" : "No clips yet"}</h3>
            <p>
              {query
                ? `Nothing in your library matched "${query}". Try a different keyword.`
                : "Paste a YouTube link or drop a local video file to generate vertical clips with active speaker tracking and kinetic subtitles."}
            </p>
            {!query && (
              <button type="button" className="btn btn-primary" onClick={onNewJob}>
                <Plus size={15} />
                <span>Create first clip</span>
              </button>
            )}
          </div>
        ) : (
          <div className="library-grid">
            {filtered.map((project) => {
              const previewClips = project.clips.slice(0, 3);
              const mediaClass =
                previewClips.length === 1
                  ? "project-card-media single"
                  : previewClips.length === 2
                    ? "project-card-media double"
                    : "project-card-media";

              return (
                <article key={project.slug} className="project-card">
                  <div
                    className={mediaClass}
                    role="button"
                    tabIndex={0}
                    onClick={() => onSelectProject(project.slug)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelectProject(project.slug);
                      }
                    }}
                    aria-label={`Open ${project.title}`}
                  >
                    {previewClips.map((clip) => (
                      <div key={clip.id} className="project-thumb-tile">
                        {clip.thumbnail_url ? (
                          <img
                            src={resolveMediaUrl(clip.thumbnail_url)}
                            alt={clip.title}
                            loading="lazy"
                          />
                        ) : (
                          <div className="project-thumb-placeholder">
                            <Film size={18} />
                          </div>
                        )}
                      </div>
                    ))}
                    {project.top_virality_score > 0 && (
                      <span className="project-score-badge">
                        {project.top_virality_score}/100
                      </span>
                    )}
                  </div>

                  <div className="project-card-body">
                    <div
                      className="project-card-title"
                      onClick={() => onSelectProject(project.slug)}
                      title={project.title}
                    >
                      {project.title}
                    </div>

                    <div className="project-card-meta">
                      <span>
                        {project.clip_count}{" "}
                        {project.clip_count === 1 ? "clip" : "clips"}
                      </span>
                      <span>
                        {formatBytes(project.total_size_bytes)}
                        {project.created_at
                          ? ` • ${formatRelativeDate(project.created_at)}`
                          : ""}
                      </span>
                    </div>

                    <div className="project-card-actions">
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => onSelectProject(project.slug)}
                      >
                        Open studio
                      </button>

                      <div style={{ display: "flex", gap: "4px" }}>
                        <button
                          type="button"
                          className="btn btn-ghost btn-icon"
                          onClick={() => onRevealPath(project.project_dir)}
                          aria-label={`Reveal ${project.title} in ${fileManagerLabel}`}
                          title={`Reveal in ${fileManagerLabel}`}
                        >
                          <FolderOpen size={15} />
                        </button>
                        <button
                          type="button"
                          className="btn btn-ghost btn-icon"
                          onClick={() => onRequestDelete(project)}
                          aria-label={`Delete ${project.title}`}
                          title="Delete project"
                        >
                          <Trash2 size={15} />
                        </button>
                      </div>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </div>
    </>
  );
}
