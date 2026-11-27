import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  Cloud,
  Copy,
  ExternalLink,
  Film,
  FolderOpen,
  Maximize2,
  Minimize2,
  Send,
  Sparkles,
  Trash2,
} from "lucide-react";
import type {
  ClipItem,
  LibraryProject,
  PublicationRecord,
  SocialStatusResponse,
} from "../types";
import { fetchProjectPublications, resolveMediaUrl } from "../lib/api";
import { openExternalUrl, setWindowFullscreen } from "../lib/desktop";
import { formatBytes, formatDuration } from "../lib/format";
import { PublishDialog } from "./PublishDialog";

type PlatformTab = "youtube_shorts" | "tiktok" | "instagram_reels";

interface ClipStudioViewProps {
  project: LibraryProject;
  socialStatus: SocialStatusResponse | null;
  fileManagerLabel: string;
  onBack: () => void;
  onRevealPath: (path: string) => void;
  onCopy: (text: string, label: string) => Promise<void>;
  onRequestDelete: (project: LibraryProject) => void;
  onOpenSocialSettings: () => void;
  onNotify: (text: string, tone?: "default" | "success" | "error") => void;
  onPublishModalChange?: (open: boolean) => void;
}

const PLATFORM_LABELS: Record<string, string> = {
  youtube: "YouTube Shorts",
  instagram: "Instagram Reels",
  x: "X",
  tiktok: "TikTok",
};

export function ClipStudioView({
  project,
  socialStatus,
  fileManagerLabel,
  onBack,
  onRevealPath,
  onCopy,
  onRequestDelete,
  onOpenSocialSettings,
  onNotify,
  onPublishModalChange,
}: ClipStudioViewProps) {
  const [selectedClipIdx, setSelectedClipIdx] = useState<number | null>(null);
  const activeIndex = selectedClipIdx ?? 0;
  const [platformTab, setPlatformTab] = useState<PlatformTab>("youtube_shorts");
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [publishOpen, setPublishOpen] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const enteredWhiteFullscreenRef = useRef(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [publicationsByClip, setPublicationsByClip] = useState<
    Record<string, PublicationRecord[]>
  >({});
  const [nowMs, setNowMs] = useState(() => Date.now());

  const enterWhiteFullscreen = useCallback(() => {
    enteredWhiteFullscreenRef.current = true;
    setIsFullscreen(true);
    void setWindowFullscreen(true);
  }, []);

  const exitWhiteFullscreen = useCallback(() => {
    setIsFullscreen(false);
    if (enteredWhiteFullscreenRef.current) {
      enteredWhiteFullscreenRef.current = false;
      void setWindowFullscreen(false);
    }
  }, []);

  // Intercept WebKit's native black AVPlayer fullscreen so fullscreen ALWAYS uses our pure-white stage
  useEffect(() => {
    const vid = videoRef.current as
      | (HTMLVideoElement & { webkitExitFullscreen?: () => void })
      | null;
    if (!vid) return;

    const onWebkitBeginFullscreen = () => {
      try {
        vid.webkitExitFullscreen?.();
      } catch {
        // ignore
      }
      enterWhiteFullscreen();
    };
    const onNativeFullscreenChange = () => {
      if (document.fullscreenElement === vid) {
        void document.exitFullscreen().catch(() => {});
        enterWhiteFullscreen();
      }
    };

    vid.addEventListener("webkitbeginfullscreen", onWebkitBeginFullscreen);
    document.addEventListener("fullscreenchange", onNativeFullscreenChange);
    return () => {
      vid.removeEventListener("webkitbeginfullscreen", onWebkitBeginFullscreen);
      document.removeEventListener("fullscreenchange", onNativeFullscreenChange);
    };
  }, [enterWhiteFullscreen, activeIndex, project.slug]);

  // Allow Esc to exit our pure-white fullscreen stage cleanly
  useEffect(() => {
    if (!isFullscreen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        exitWhiteFullscreen();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isFullscreen, exitWhiteFullscreen]);

  // Only exit fullscreen on unmount if Clip Studio itself entered white-stage fullscreen
  useEffect(() => {
    return () => {
      if (enteredWhiteFullscreenRef.current) {
        enteredWhiteFullscreenRef.current = false;
        void setWindowFullscreen(false);
      }
    };
  }, []);

  useEffect(() => {
    setSelectedClipIdx(null);
    setPublicationsByClip({});
    let cancelled = false;
    void fetchProjectPublications(project.slug)
      .then((res) => {
        if (!cancelled) setPublicationsByClip(res.publications ?? {});
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [project.slug]);

  useEffect(() => {
    onPublishModalChange?.(publishOpen);
  }, [publishOpen, onPublishModalChange]);

  const activeClip: ClipItem | undefined = project.clips[activeIndex] ?? project.clips[0];
  const clipPublications = useMemo(
    () => (activeClip ? publicationsByClip[String(activeClip.index)] ?? [] : []),
    [activeClip, publicationsByClip]
  );

  const liveUrls = useMemo(
    () =>
      Array.from(
        new Set(
          clipPublications
            .map((p) => p.url)
            .filter((u): u is string => Boolean(u))
        )
      ),
    [clipPublications]
  );

  // Compute remaining minutes in Content Rewards 30-minute post-to-submit window
  const latestPubMs = useMemo(() => {
    let latest = 0;
    for (const p of clipPublications) {
      if (!p.url) continue;
      const t = Date.parse(p.published_at);
      if (!Number.isNaN(t)) latest = Math.max(latest, t);
    }
    return latest;
  }, [clipPublications]);

  const submitWindowMinsLeft = latestPubMs
    ? Math.max(0, Math.ceil((latestPubMs + 30 * 60 * 1000 - nowMs) / 60000))
    : 0;

  useEffect(() => {
    if (submitWindowMinsLeft <= 0) return;
    const id = window.setInterval(() => setNowMs(Date.now()), 30000);
    return () => window.clearInterval(id);
  }, [submitWindowMinsLeft]);

  const handleCopy = async (key: string, text: string, label: string) => {
    if (!text.trim()) return;
    await onCopy(text, label);
    setCopiedKey(key);
    window.setTimeout(() => {
      setCopiedKey((curr) => (curr === key ? null : curr));
    }, 1500);
  };

  if (!activeClip) {
    return (
      <>
        <header className="workspace-header">
          <div className="header-left">
            <button type="button" className="btn btn-ghost btn-sm" onClick={onBack}>
              <ArrowLeft size={15} />
              <span>Library</span>
            </button>
            <h1 className="header-title">{project.title}</h1>
          </div>
        </header>
        <div className="workspace-body">
          <div className="empty-state">
            <h3>No rendered clips found</h3>
            <p>This project folder does not contain any MP4 clips yet.</p>
          </div>
        </div>
      </>
    );
  }

  const seo = activeClip.seo_pack ?? {};
  const yt = seo.youtube_shorts;
  const tt = seo.tiktok;
  const ig = seo.instagram_reels;

  const hasAnySeo = Boolean(
    yt?.description ||
      (yt?.title_options && yt.title_options.length > 0) ||
      tt?.caption ||
      ig?.caption
  );

  const isLandscape = project.aspect_ratio === "original";

  // Level 1: Clips Gallery grid (matches Projects Library look & feel)
  if (selectedClipIdx === null) {
    return (
      <>
        <header className="workspace-header">
          <div className="header-left">
            <button type="button" className="btn btn-ghost btn-sm" onClick={onBack}>
              <ArrowLeft size={15} />
              <span>Library</span>
            </button>
            <h1 className="header-title" title={project.title}>
              {project.title}
            </h1>
            <span className="header-subtitle">
              {project.clip_count} {project.clip_count === 1 ? "clip" : "clips"}
            </span>
          </div>

          <div className="header-actions">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onRevealPath(project.assets_dir)}
            >
              <FolderOpen size={14} />
              <span>Assets folder</span>
            </button>
            <button
              type="button"
              className="btn btn-ghost btn-icon"
              onClick={() => onRequestDelete(project)}
              aria-label="Delete project"
              title="Delete project"
            >
              <Trash2 size={15} />
            </button>
          </div>
        </header>

        <div className="workspace-body scroller">
          <div className="clip-gallery-grid">
            {project.clips.map((clip, i) => {
              const pubs = publicationsByClip[String(clip.index)] ?? [];
              const hasPublished = pubs.some((p) => p.status === "published" || p.status === "draft_sent");
              return (
                <button
                  key={clip.id}
                  type="button"
                  className="clip-gallery-card"
                  onClick={() => setSelectedClipIdx(i)}
                >
                  <div className={`clip-gallery-media${isLandscape ? " landscape" : ""}`}>
                    {clip.thumbnail_url ? (
                      <img
                        src={resolveMediaUrl(clip.thumbnail_url)}
                        alt={clip.title}
                        loading="lazy"
                      />
                    ) : (
                      <div className="project-thumb-placeholder">
                        <Film size={22} />
                      </div>
                    )}
                    <span className="clip-gallery-badge top-left">Clip {clip.index}</span>
                    {clip.virality_score > 0 && (
                      <span className="clip-gallery-badge top-right">
                        <Sparkles size={11} />
                        <span>{clip.virality_score}/100</span>
                      </span>
                    )}
                    {hasPublished ? (
                      <span className="clip-gallery-badge bottom-left">Published</span>
                    ) : clip.stored_in_drive ? (
                      <span className="clip-gallery-badge bottom-left">
                        <Cloud size={11} />
                        <span>Drive</span>
                      </span>
                    ) : null}
                    {clip.duration > 0 && (
                      <span className="clip-gallery-badge bottom-right">
                        {formatDuration(clip.duration)}
                      </span>
                    )}
                  </div>

                  <div className="clip-gallery-body">
                    <div className="clip-gallery-title" title={clip.title}>
                      {clip.title}
                    </div>
                    {clip.hook_rationale && (
                      <div className="clip-gallery-rationale">{clip.hook_rationale}</div>
                    )}
                    <div className="clip-gallery-meta">
                      <span>{(clip.hook_type || "highlight").replace(/_/g, " ")}</span>
                      {clip.file_size_bytes ? <span>{formatBytes(clip.file_size_bytes)}</span> : null}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </>
    );
  }

  return (
    <>
      <header className="workspace-header">
        <div className="header-left">
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setSelectedClipIdx(null)}
          >
            <ArrowLeft size={15} />
            <span>All clips</span>
          </button>
          <h1 className="header-title" title={project.title}>
            {project.title}
          </h1>
          <span className="header-subtitle">
            Clip {activeClip.index} of {project.clips.length}
          </span>
        </div>

        <div className="header-actions">
          {project.clips.length > 1 && (
            <div style={{ display: "inline-flex", gap: "4px", marginRight: "4px" }}>
              <button
                type="button"
                className="btn btn-secondary btn-icon"
                disabled={activeIndex <= 0}
                onClick={() => setSelectedClipIdx(Math.max(0, activeIndex - 1))}
                aria-label="Previous clip"
                title="Previous clip"
              >
                <ChevronLeft size={15} />
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-icon"
                disabled={activeIndex >= project.clips.length - 1}
                onClick={() => setSelectedClipIdx(Math.min(project.clips.length - 1, activeIndex + 1))}
                aria-label="Next clip"
                title="Next clip"
              >
                <ChevronRight size={15} />
              </button>
            </div>
          )}
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => setPublishOpen(true)}
          >
            <Send size={13} />
            <span>Publish clip</span>
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => onRevealPath(project.assets_dir)}
          >
            <FolderOpen size={14} />
            <span>Assets folder</span>
          </button>
          <button
            type="button"
            className="btn btn-ghost btn-icon"
            onClick={() => onRequestDelete(project)}
            aria-label="Delete project"
            title="Delete project"
          >
            <Trash2 size={15} />
          </button>
        </div>
      </header>

      <div className="studio-layout">
        {/* Left: Vertical Video Stage & Clip Switcher */}
        <section className="studio-stage-column" aria-label="Video player">
          <div className={`video-stage${isFullscreen ? " is-fullscreen" : ""}`}>
            {isFullscreen && (
              <button
                type="button"
                className="btn btn-secondary btn-sm fullscreen-exit-btn"
                onClick={exitWhiteFullscreen}
              >
                <Minimize2 size={14} />
                <span>Exit full screen</span>
              </button>
            )}
            <video
              ref={videoRef}
              key={activeClip.video_url}
              src={resolveMediaUrl(activeClip.video_url)}
              poster={
                activeClip.thumbnail_url
                  ? resolveMediaUrl(activeClip.thumbnail_url)
                  : undefined
              }
              controls
              playsInline
              preload="metadata"
            />
          </div>

          <div className="stage-toolbar">
            <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={enterWhiteFullscreen}
                title="View clip full screen on a white background"
              >
                <Maximize2 size={14} />
                <span>Full screen</span>
              </button>
              {activeClip.drive_url && (
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => openExternalUrl(activeClip.drive_url!)}
                >
                  <ExternalLink size={14} />
                  <span>Open in Google Drive</span>
                </button>
              )}
              {activeClip.video_path && !activeClip.stored_in_drive && (
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => onRevealPath(activeClip.video_path!)}
                >
                  <FolderOpen size={14} />
                  <span>Reveal in {fileManagerLabel}</span>
                </button>
              )}
              {activeClip.video_path && !activeClip.stored_in_drive && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() =>
                    handleCopy("video-path", activeClip.video_path!, "Clip path")
                  }
                >
                  {copiedKey === "video-path" ? <Check size={14} /> : <Copy size={14} />}
                  <span>Copy path</span>
                </button>
              )}
            </div>

            <span className="header-subtitle" style={{ fontVariantNumeric: "tabular-nums" }}>
              {formatDuration(activeClip.duration)}
              {activeClip.file_size_bytes
                ? ` • ${formatBytes(activeClip.file_size_bytes)}`
                : ""}
            </span>
          </div>
        </section>

        {/* Right: Hook Analysis & Platform Distribution Pack */}
        <section className="studio-inspector scroller" aria-label="Clip details and SEO copy">
          <div className="inspector-header">
            <h2 className="inspector-title">{activeClip.title}</h2>
            <div className="pill-row">
              {activeClip.virality_score > 0 && (
                <span className="meta-pill accent">
                  <Sparkles size={13} />
                  <span>Virality {activeClip.virality_score}/100</span>
                </span>
              )}
              {activeClip.hook_type && (
                <span className="meta-pill">
                  {activeClip.hook_type.replace(/_/g, " ")}
                </span>
              )}
              {activeClip.duration > 0 && (
                <span className="meta-pill">{formatDuration(activeClip.duration)}</span>
              )}
            </div>
          </div>

          {activeClip.hook_rationale && (
            <div className="inspector-panel">
              <div className="panel-heading-row">
                <h3 className="panel-heading">Why this hook works</h3>
              </div>
              <p className="rationale-text">{activeClip.hook_rationale}</p>
            </div>
          )}

          {clipPublications.length > 0 && (
            <div className="inspector-panel">
              <div className="panel-heading-row">
                <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                  <h3 className="panel-heading">Published links</h3>
                  {submitWindowMinsLeft > 0 && (
                    <span className="meta-pill accent">
                      <Clock size={12} />
                      <span>{submitWindowMinsLeft}m left in 30m submit window</span>
                    </span>
                  )}
                </div>
                {liveUrls.length > 0 && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() =>
                      handleCopy(
                        "all-live-urls",
                        liveUrls.join("\n"),
                        "All live post URLs"
                      )
                    }
                  >
                    {copiedKey === "all-live-urls" ? <Check size={13} /> : <Copy size={13} />}
                    <span>Copy all URLs</span>
                  </button>
                )}
              </div>

              <div className="pub-results-list">
                {clipPublications.map((pub, idx) => (
                  <div key={`${pub.platform}-${idx}`} className="pub-result-row">
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontWeight: 600, fontSize: "13px" }}>
                        {PLATFORM_LABELS[pub.platform] ?? pub.platform}
                        {pub.status === "draft_sent" ? " (TikTok Inbox Draft)" : ""}
                      </div>
                      {pub.url && (
                        <div className="form-hint" style={{ wordBreak: "break-all" }}>
                          {pub.url}
                        </div>
                      )}
                    </div>
                    {pub.url && (
                      <div style={{ display: "flex", gap: "4px", flexShrink: 0 }}>
                        <button
                          type="button"
                          className="btn btn-ghost btn-icon"
                          aria-label={`Copy ${pub.platform} link`}
                          onClick={() =>
                            handleCopy(`pub-${idx}`, pub.url!, `${pub.platform} URL`)
                          }
                        >
                          {copiedKey === `pub-${idx}` ? <Check size={14} /> : <Copy size={14} />}
                        </button>
                        <button
                          type="button"
                          className="btn btn-ghost btn-icon"
                          aria-label={`Open ${pub.platform} link`}
                          onClick={() => void openExternalUrl(pub.url!)}
                        >
                          <ExternalLink size={14} />
                        </button>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="inspector-panel">
            <div className="panel-heading-row">
              <h3 className="panel-heading">Creator distribution pack</h3>
              <div className="segmented-tabs" role="tablist" aria-label="Distribution platform">
                <button
                  type="button"
                  role="tab"
                  aria-selected={platformTab === "youtube_shorts"}
                  className={`segmented-tab${platformTab === "youtube_shorts" ? " active" : ""}`}
                  onClick={() => setPlatformTab("youtube_shorts")}
                >
                  YouTube Shorts
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={platformTab === "tiktok"}
                  className={`segmented-tab${platformTab === "tiktok" ? " active" : ""}`}
                  onClick={() => setPlatformTab("tiktok")}
                >
                  TikTok
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={platformTab === "instagram_reels"}
                  className={`segmented-tab${platformTab === "instagram_reels" ? " active" : ""}`}
                  onClick={() => setPlatformTab("instagram_reels")}
                >
                  Instagram Reels
                </button>
              </div>
            </div>

            {!hasAnySeo ? (
              <p className="rationale-text">
                No SEO copy metadata was saved alongside this clip.
              </p>
            ) : platformTab === "youtube_shorts" ? (
              <>
                {yt?.title_options && yt.title_options.length > 0 && (
                  <div className="copy-block">
                    <div className="copy-block-header">
                      <span className="copy-block-label">Title options</span>
                    </div>
                    <div className="title-options-list">
                      {yt.title_options.map((titleOpt, idx) => (
                        <div key={idx} className="title-option-row">
                          <span>{titleOpt}</span>
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            onClick={() =>
                              handleCopy(`yt-title-${idx}`, titleOpt, "YouTube title")
                            }
                          >
                            {copiedKey === `yt-title-${idx}` ? (
                              <Check size={13} />
                            ) : (
                              <Copy size={13} />
                            )}
                            <span>Copy</span>
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {yt?.description && (
                  <div className="copy-block">
                    <div className="copy-block-header">
                      <span className="copy-block-label">Description</span>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          handleCopy("yt-desc", yt.description!, "YouTube description")
                        }
                      >
                        {copiedKey === "yt-desc" ? <Check size={13} /> : <Copy size={13} />}
                        <span>Copy description</span>
                      </button>
                    </div>
                    <div className="copy-box">{yt.description}</div>
                  </div>
                )}

                {yt?.tags && yt.tags.length > 0 && (
                  <div className="copy-block">
                    <div className="copy-block-header">
                      <span className="copy-block-label">Tags</span>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() =>
                          handleCopy("yt-tags", yt.tags!.join(", "), "YouTube tags")
                        }
                      >
                        {copiedKey === "yt-tags" ? <Check size={13} /> : <Copy size={13} />}
                        <span>Copy tags</span>
                      </button>
                    </div>
                    <div className="tag-cloud">
                      {yt.tags.map((tag, idx) => (
                        <span key={idx} className="tag-chip">
                          {tag}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : platformTab === "tiktok" ? (
              <>
                {tt?.caption && (
                  <div className="copy-block">
                    <div className="copy-block-header">
                      <span className="copy-block-label">Caption</span>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          handleCopy("tt-caption", tt.caption!, "TikTok caption")
                        }
                      >
                        {copiedKey === "tt-caption" ? <Check size={13} /> : <Copy size={13} />}
                        <span>Copy caption</span>
                      </button>
                    </div>
                    <div className="copy-box">{tt.caption}</div>
                  </div>
                )}

                {tt?.recommended_sound && (
                  <div className="copy-block">
                    <span className="copy-block-label">Recommended sound</span>
                    <div className="copy-box">{tt.recommended_sound}</div>
                  </div>
                )}

                {tt?.hashtags && tt.hashtags.length > 0 && (
                  <div className="copy-block">
                    <div className="copy-block-header">
                      <span className="copy-block-label">Hashtags</span>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() =>
                          handleCopy(
                            "tt-tags",
                            tt.hashtags!.map((h) => `#${h.replace(/^#/, "")}`).join(" "),
                            "TikTok hashtags"
                          )
                        }
                      >
                        {copiedKey === "tt-tags" ? <Check size={13} /> : <Copy size={13} />}
                        <span>Copy hashtags</span>
                      </button>
                    </div>
                    <div className="tag-cloud">
                      {tt.hashtags.map((h, idx) => (
                        <span key={idx} className="tag-chip">
                          #{h.replace(/^#/, "")}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <>
                {ig?.caption && (
                  <div className="copy-block">
                    <div className="copy-block-header">
                      <span className="copy-block-label">Caption</span>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          handleCopy("ig-caption", ig.caption!, "Instagram caption")
                        }
                      >
                        {copiedKey === "ig-caption" ? <Check size={13} /> : <Copy size={13} />}
                        <span>Copy caption</span>
                      </button>
                    </div>
                    <div className="copy-box">{ig.caption}</div>
                  </div>
                )}

                {ig?.call_to_action && (
                  <div className="copy-block">
                    <span className="copy-block-label">Call to action</span>
                    <div className="copy-box">{ig.call_to_action}</div>
                  </div>
                )}

                {ig?.hashtags && ig.hashtags.length > 0 && (
                  <div className="copy-block">
                    <div className="copy-block-header">
                      <span className="copy-block-label">Hashtags</span>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() =>
                          handleCopy(
                            "ig-tags",
                            ig.hashtags!.map((h) => `#${h.replace(/^#/, "")}`).join(" "),
                            "Instagram hashtags"
                          )
                        }
                      >
                        {copiedKey === "ig-tags" ? <Check size={13} /> : <Copy size={13} />}
                        <span>Copy hashtags</span>
                      </button>
                    </div>
                    <div className="tag-cloud">
                      {ig.hashtags.map((h, idx) => (
                        <span key={idx} className="tag-chip">
                          #{h.replace(/^#/, "")}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        </section>
      </div>

      <PublishDialog
        open={publishOpen}
        projectSlug={project.slug}
        clip={activeClip}
        socialStatus={socialStatus}
        onClose={() => setPublishOpen(false)}
        onPublished={(clipIdx, updated) => {
          setPublicationsByClip((prev) => ({
            ...prev,
            [String(clipIdx)]: updated,
          }));
          setNowMs(Date.now());
        }}
        onOpenSocialSettings={onOpenSocialSettings}
        onNotify={onNotify}
      />
    </>
  );
}
