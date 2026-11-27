import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Circle,
  Loader2,
  Plus,
  XCircle,
} from "lucide-react";
import type { JobItem } from "../types";
import { formatLogTime, formatRelativeDate } from "../lib/format";

interface QueueViewProps {
  jobs: JobItem[];
  onNewJob: () => void;
  onOpenProject: (slug: string) => void;
}

const PIPELINE_STAGES = [
  { id: "ingesting", label: "Ingest", minPct: 5 },
  { id: "transcribing", label: "Transcribe", minPct: 25 },
  { id: "analyzing", label: "Hook scoring", minPct: 45 },
  { id: "tracking", label: "Speaker track", minPct: 60 },
  { id: "rendering", label: "Render", minPct: 80 },
];

function getStageState(
  job: JobItem,
  stageIndex: number
): "done" | "active" | "pending" {
  if (job.status === "completed") return "done";
  if (job.status === "queued") return "pending";

  const stageMap: Record<string, number> = {
    ingesting: 0,
    transcribing: 1,
    analyzing: 2,
    processing_clip: 3,
    extracting: 3,
    tracking: 3,
    rendering: 4,
    completed: 5,
  };
  const currentIdx = stageMap[job.stage] ?? 0;
  if (stageIndex < currentIdx) return "done";
  if (stageIndex === currentIdx) return "active";
  return "pending";
}

export function QueueView({ jobs, onNewJob, onOpenProject }: QueueViewProps) {
  return (
    <>
      <header className="workspace-header">
        <div className="header-left">
          <h1 className="header-title">Processing queue</h1>
          <span className="header-subtitle">
            Live pipeline progress and activity log
          </span>
        </div>

        <div className="header-actions">
          <button type="button" className="btn btn-primary btn-sm" onClick={onNewJob}>
            <Plus size={14} />
            <span>Add job</span>
          </button>
        </div>
      </header>

      <div className="workspace-body scroller">
        <div className="queue-container">
          {jobs.length === 0 ? (
            <div className="empty-state">
              <div className="empty-state-icon">
                <Activity size={20} />
              </div>
              <h3>Queue is empty</h3>
              <p>
                Jobs submitted during this session appear here with live stage progress,
                active speaker tracking updates, and render logs.
              </p>
              <button type="button" className="btn btn-primary" onClick={onNewJob}>
                <Plus size={15} />
                <span>Start a job</span>
              </button>
            </div>
          ) : (
            jobs.map((job) => (
              <article key={job.task_id} className="job-card">
                <div className="job-card-top">
                  <div style={{ minWidth: 0 }}>
                    <div className="job-source-title">{job.source_label}</div>
                    <div className="form-hint" style={{ marginTop: "4px" }}>
                      {job.aspect_ratio === "9:16"
                        ? "9:16 vertical"
                        : job.aspect_ratio === "gaming_split"
                          ? "Gaming split (9:16)"
                          : "Original framing"}
                      {" • "}
                      {job.clip_video
                        ? `${job.num_clips ?? 3} ${(job.num_clips ?? 3) === 1 ? "clip" : "clips"}`
                        : "Full video"}
                      {" • "}
                      {job.burn_subtitles ? "Subtitles on" : "Subtitles off"}
                      {job.created_at ? ` • ${formatRelativeDate(job.created_at)}` : ""}
                    </div>
                  </div>

                  <span className={`job-status-badge ${job.status}`}>
                    {job.status === "processing" && <Loader2 size={13} />}
                    {job.status === "completed" && <CheckCircle2 size={13} />}
                    {job.status === "failed" && <XCircle size={13} />}
                    <span>
                      {job.status === "processing"
                        ? `${job.percent}%`
                        : job.status === "queued"
                          ? "Queued"
                          : job.status === "completed"
                            ? "Completed"
                            : "Failed"}
                    </span>
                  </span>
                </div>

                <div>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontSize: "12.5px",
                      color: "var(--text-muted)",
                      marginBottom: "6px",
                    }}
                  >
                    <span>{job.message}</span>
                    <span style={{ fontVariantNumeric: "tabular-nums" }}>
                      {job.percent}%
                    </span>
                  </div>
                  <div className="progress-track">
                    <div
                      className={`progress-fill ${job.status}`}
                      style={{ width: `${Math.max(2, Math.min(100, job.percent))}%` }}
                    />
                  </div>
                </div>

                <div className="stage-steps">
                  {PIPELINE_STAGES.map((stage, idx) => {
                    const st = getStageState(job, idx);
                    return (
                      <div key={stage.id} className={`stage-step ${st}`}>
                        {st === "done" ? (
                          <CheckCircle2 size={13} />
                        ) : st === "active" ? (
                          <Loader2 size={13} />
                        ) : (
                          <Circle size={12} />
                        )}
                        <span>{stage.label}</span>
                      </div>
                    );
                  })}
                </div>

                {job.error && (
                  <div className="inline-banner error" style={{ margin: 0 }}>
                    <span>{job.error}</span>
                  </div>
                )}

                {job.logs && job.logs.length > 0 && (
                  <div className="log-feed scroller" aria-label="Job logs">
                    {job.logs.slice(-20).map((entry, idx) => (
                      <div key={idx} className="log-row">
                        <span className="log-time">{formatLogTime(entry.timestamp)}</span>
                        <span className="log-pct">{entry.percent}%</span>
                        <span>{entry.message}</span>
                      </div>
                    ))}
                  </div>
                )}

                {job.status === "completed" && job.project_slug && (
                  <div style={{ display: "flex", justifyContent: "flex-end" }}>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => onOpenProject(job.project_slug!)}
                    >
                      <span>Open in studio</span>
                      <ArrowRight size={14} />
                    </button>
                  </div>
                )}
              </article>
            ))
          )}
        </div>
      </div>
    </>
  );
}
