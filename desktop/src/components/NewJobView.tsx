import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Download,
  FileVideo,
  Globe,
  Link2,
  Loader2,
  Minus,
  Plus,
  Send,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import type {
  CampaignBrowserStatus,
  CampaignPreset,
  SocialPlatformKey,
  SocialStatusResponse,
  SystemStatus,
} from "../types";
import {
  createJob,
  deleteCampaign,
  fetchCampaignBrowserStatus,
  fetchCampaigns,
  importCampaignFromBrowser,
  openCampaignBrowser,
  uploadVideoJob,
} from "../lib/api";
import {
  isTauriRuntime,
  pickLocalVideoFile,
  subscribeFileDrop,
} from "../lib/desktop";
import { isValidYouTubeUrl } from "../lib/format";

type SourceMode = "youtube" | "local";

const ALL_PLATFORMS: SocialPlatformKey[] = ["youtube", "instagram", "tiktok", "x"];
const PLATFORM_LABELS: Record<SocialPlatformKey, string> = {
  youtube: "YouTube Shorts",
  instagram: "Instagram Reels",
  tiktok: "TikTok",
  x: "X (Twitter)",
};

interface NewJobViewProps {
  systemStatus: SystemStatus | null;
  socialStatus: SocialStatusResponse | null;
  engineReady: boolean;
  onJobCreated: (taskId: string) => void;
  onOpenSettings: () => void;
  onOpenSocialSettings: () => void;
}

const VIDEO_EXT_RE = /\.(mp4|mov|mkv|webm|m4v|avi)$/i;

export function NewJobView({
  systemStatus,
  socialStatus,
  engineReady,
  onJobCreated,
  onOpenSettings,
  onOpenSocialSettings,
}: NewJobViewProps) {
  const [sourceMode, setSourceMode] = useState<SourceMode>("youtube");
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [localPath, setLocalPath] = useState<string | null>(null);
  const [browserFile, setBrowserFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);

  const [aspectRatio, setAspectRatio] = useState<"9:16" | "gaming_split" | "original">("gaming_split");
  const [clipVideo, setClipVideo] = useState(true);
  const [autoClipCount, setAutoClipCount] = useState(true);
  const [numClips, setNumClips] = useState(3);
  const [autoPublish, setAutoPublish] = useState(false);
  const [autoPubPlatforms, setAutoPubPlatforms] = useState<SocialPlatformKey[]>([]);
  const [autoPubMinScore, setAutoPubMinScore] = useState(80);
  const [autoPubPrivacy, setAutoPubPrivacy] = useState<"public" | "unlisted" | "private">("public");

  const connectedPlatforms = ALL_PLATFORMS.filter((p) => socialStatus?.platforms?.[p]?.connected);

  useEffect(() => {
    if (!autoPublish || autoPubPlatforms.length > 0) return;
    if (connectedPlatforms.length > 0) {
      setAutoPubPlatforms(connectedPlatforms);
    }
  }, [autoPublish, socialStatus]);

  const toggleAutoPubPlatform = (plat: SocialPlatformKey) => {
    setAutoPubPlatforms((prev) =>
      prev.includes(plat) ? prev.filter((p) => p !== plat) : [...prev, plat]
    );
  };
  const [burnSubtitles, setBurnSubtitles] = useState(true);
  const [userFocus, setUserFocus] = useState("");
  const [campaigns, setCampaigns] = useState<CampaignPreset[]>([]);
  const [selectedCampaignId, setSelectedCampaignId] = useState<string | null>(null);
  const [visualRuleCheck, setVisualRuleCheck] = useState(true);
  const [browserStatus, setBrowserStatus] = useState<CampaignBrowserStatus | null>(null);
  const [openingChrome, setOpeningChrome] = useState(false);
  const [importingCampaign, setImportingCampaign] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const selectedCampaign = campaigns.find((c) => c.id === selectedCampaignId) || null;

  useEffect(() => {
    if (!engineReady) return;
    void fetchCampaigns()
      .then((res) => setCampaigns(res.campaigns || []))
      .catch(() => {});
    void fetchCampaignBrowserStatus()
      .then(setBrowserStatus)
      .catch(() => {});
  }, [engineReady]);

  useEffect(() => {
    if (!engineReady || !browserStatus?.running) return;
    const timer = window.setInterval(() => {
      void fetchCampaigns()
        .then((res) => {
          const next = res.campaigns || [];
          setCampaigns((prev) => {
            if (next.length > 0 && (prev.length === 0 || next[0].updated_at !== prev[0]?.updated_at || next[0].id !== prev[0]?.id)) {
              const newest = next[0];
              setSelectedCampaignId(newest.id);
              if (newest.reference_url && !youtubeUrl.trim()) setYoutubeUrl(newest.reference_url);
              if (newest.focus_prompt) setUserFocus(newest.focus_prompt);
            }
            return next;
          });
        })
        .catch(() => {});
    }, 2000);
    return () => window.clearInterval(timer);
  }, [engineReady, browserStatus?.running]);

  const applyCampaignPreset = (camp: CampaignPreset | null) => {
    if (!camp) {
      setSelectedCampaignId(null);
      return;
    }
    setSelectedCampaignId(camp.id);
    if (camp.reference_url && !youtubeUrl.trim() && isValidYouTubeUrl(camp.reference_url)) {
      setSourceMode("youtube");
      setYoutubeUrl(camp.reference_url);
    }
    if (camp.focus_prompt) {
      setUserFocus(camp.focus_prompt);
    }
  };

  const handleOpenCampaignChrome = async () => {
    setOpeningChrome(true);
    setErrorMsg(null);
    try {
      const st = await openCampaignBrowser("https://contentrewards.com/c/campaigns");
      setBrowserStatus(st);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not open Chrome.");
    } finally {
      setOpeningChrome(false);
    }
  };

  const handleImportCampaignFromChrome = async () => {
    setImportingCampaign(true);
    setErrorMsg(null);
    try {
      const st = await fetchCampaignBrowserStatus().catch(() => null);
      if (st) setBrowserStatus(st);
      const res = await importCampaignFromBrowser();
      const imported = res.campaign;
      setCampaigns((prev) => [imported, ...prev.filter((c) => c.id !== imported.id)]);
      applyCampaignPreset(imported);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not import campaign from Chrome.");
    } finally {
      setImportingCampaign(false);
    }
  };

  const handleDeleteCampaign = async (id: string) => {
    try {
      await deleteCampaign(id);
      setCampaigns((prev) => prev.filter((c) => c.id !== id));
      if (selectedCampaignId === id) setSelectedCampaignId(null);
    } catch {
      // ignore
    }
  };

  // Native Tauri drag-and-drop captures exact disk paths without HTTP upload duplication
  useEffect(() => {
    let cleanup: (() => void) | undefined;
    void subscribeFileDrop(
      (paths) => {
        const videoPath = paths.find((p) => VIDEO_EXT_RE.test(p)) ?? paths[0];
        if (videoPath) {
          setSourceMode("local");
          setLocalPath(videoPath);
          setBrowserFile(null);
          setErrorMsg(null);
        }
      },
      (hovering) => setDragging(hovering)
    ).then((unlisten) => {
      cleanup = unlisten;
    });
    return () => {
      cleanup?.();
    };
  }, []);

  const missingAssemblyKey =
    systemStatus !== null && !systemStatus.api_keys?.ASSEMBLYAI_KEY?.configured;

  const missingFfmpeg =
    systemStatus !== null && !systemStatus.ffmpeg?.available;

  const selectedFileLabel = localPath
    ? localPath.split(/[\\/]/).pop() || localPath
    : browserFile?.name || null;

  const handleChooseFile = async () => {
    setErrorMsg(null);
    if (isTauriRuntime()) {
      const picked = await pickLocalVideoFile();
      if (picked) {
        setLocalPath(picked);
        setBrowserFile(null);
      }
      return;
    }
    fileInputRef.current?.click();
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);

    if (!engineReady) {
      setErrorMsg("The ClippedAI engine is not connected yet. Open Settings to check its status.");
      return;
    }

    if (sourceMode === "youtube") {
      if (!youtubeUrl.trim()) {
        setErrorMsg("Paste a YouTube video URL to continue.");
        return;
      }
      if (!isValidYouTubeUrl(youtubeUrl)) {
        setErrorMsg("Enter a valid YouTube watch, live, or youtu.be link.");
        return;
      }
    } else if (!localPath && !browserFile) {
      setErrorMsg("Select or drop a local video file to continue.");
      return;
    }

    setSubmitting(true);
    try {
      let res: { task_id: string };
      const requestedClips = clipVideo ? (autoClipCount ? 0 : numClips) : 1;
      const autoPubPayload =
        autoPublish && autoPubPlatforms.length > 0
          ? {
              auto_publish: true,
              auto_publish_platforms: autoPubPlatforms,
              auto_publish_min_score: autoPubMinScore,
              auto_publish_privacy: autoPubPrivacy,
            }
          : { auto_publish: false };

      if (sourceMode === "youtube") {
        res = await createJob({
          youtube_url: youtubeUrl.trim(),
          aspect_ratio: aspectRatio,
          clip_video: clipVideo,
          num_clips: requestedClips,
          burn_subtitles: burnSubtitles,
          user_focus: userFocus.trim() || undefined,
          campaign_id: selectedCampaignId || undefined,
          visual_rule_check: selectedCampaignId ? visualRuleCheck : false,
          ...autoPubPayload,
        });
      } else if (localPath) {
        res = await createJob({
          local_file_path: localPath,
          aspect_ratio: aspectRatio,
          clip_video: clipVideo,
          num_clips: requestedClips,
          burn_subtitles: burnSubtitles,
          user_focus: userFocus.trim() || undefined,
          campaign_id: selectedCampaignId || undefined,
          visual_rule_check: selectedCampaignId ? visualRuleCheck : false,
          ...autoPubPayload,
        });
      } else if (browserFile) {
        res = await uploadVideoJob(browserFile, {
          aspect_ratio: aspectRatio,
          clip_video: clipVideo,
          num_clips: requestedClips,
          burn_subtitles: burnSubtitles,
          user_focus: userFocus.trim() || undefined,
          campaign_id: selectedCampaignId || undefined,
          visual_rule_check: selectedCampaignId ? visualRuleCheck : false,
        });
      } else {
        throw new Error("No video source selected.");
      }

      setYoutubeUrl("");
      setLocalPath(null);
      setBrowserFile(null);
      setUserFocus("");
      onJobCreated(res.task_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to start processing job.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <header className="workspace-header">
        <div className="header-left">
          <h1 className="header-title">New clip</h1>
          <span className="header-subtitle">
            Turn a YouTube video or local recording into platform-ready clips
          </span>
        </div>
      </header>

      <div className="workspace-body scroller">
        <div className="composer-container">
          {(missingAssemblyKey || missingFfmpeg) && (
            <div className="inline-banner warning" style={{ margin: 0 }}>
              <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                <AlertCircle size={16} />
                <span>
                  {missingFfmpeg
                    ? "FFmpeg was not found on your system PATH. Install FFmpeg before rendering clips."
                    : "AssemblyAI API key is required for speech diarization and word timestamps."}
                </span>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={onOpenSettings}
              >
                Open settings
              </button>
            </div>
          )}

          <div className="composer-hero">
            <h2>Start a new clipping job</h2>
            <p>
              ClippedAI transcribes speakers, scores high-retention hooks, tracks the active
              speaker with lip-sync detection, and exports clips with thumbnails and SEO copy.
            </p>
          </div>

          <form className="composer-card" onSubmit={handleSubmit}>
            <div className="segmented-tabs" role="tablist" aria-label="Video source type">
              <button
                type="button"
                role="tab"
                aria-selected={sourceMode === "youtube"}
                className={`segmented-tab${sourceMode === "youtube" ? " active" : ""}`}
                onClick={() => {
                  setSourceMode("youtube");
                  setErrorMsg(null);
                }}
              >
                YouTube URL
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={sourceMode === "local"}
                className={`segmented-tab${sourceMode === "local" ? " active" : ""}`}
                onClick={() => {
                  setSourceMode("local");
                  setErrorMsg(null);
                }}
              >
                Local video file
              </button>
            </div>

            {sourceMode === "youtube" ? (
              <div className="form-field">
                <label htmlFor="youtube-url-input" className="form-label">
                  YouTube link
                </label>
                <div style={{ position: "relative" }}>
                  <input
                    id="youtube-url-input"
                    type="url"
                    className="text-input"
                    placeholder="https://www.youtube.com/watch?v=..."
                    value={youtubeUrl}
                    onChange={(e) => setYoutubeUrl(e.target.value)}
                    autoFocus
                  />
                </div>
                <span className="form-hint">
                  Cached sources and transcripts are reused automatically on repeat runs.
                </span>
              </div>
            ) : (
              <div className="form-field">
                <span className="form-label">Video file</span>
                <div
                  className={`dropzone${dragging ? " dragging" : ""}`}
                  role="button"
                  tabIndex={0}
                  onClick={handleChooseFile}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      void handleChooseFile();
                    }
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragging(false);
                    const file = e.dataTransfer.files?.[0];
                    if (file) {
                      setBrowserFile(file);
                      setLocalPath(null);
                      setErrorMsg(null);
                    }
                  }}
                >
                  <Upload size={22} color="var(--ink-soft)" />
                  {selectedFileLabel ? (
                    <div className="dropzone-file-pill">
                      <FileVideo size={15} />
                      <span className="dropzone-file-name">{selectedFileLabel}</span>
                      <button
                        type="button"
                        aria-label="Clear selected file"
                        onClick={(ev) => {
                          ev.stopPropagation();
                          setLocalPath(null);
                          setBrowserFile(null);
                        }}
                      >
                        <X size={14} />
                      </button>
                    </div>
                  ) : (
                    <>
                      <strong style={{ fontSize: "14px", fontWeight: 600 }}>
                        Drop a video here, or click to browse
                      </strong>
                      <span className="form-hint">
                        MP4, MOV, MKV, or WebM. Processed directly from disk without copying.
                      </span>
                    </>
                  )}
                </div>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept="video/*"
                  className="sr-only"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) {
                      setBrowserFile(file);
                      setLocalPath(null);
                      setErrorMsg(null);
                    }
                  }}
                />
              </div>
            )}

            <div className="live-campaign-box">
              <div className="live-campaign-head">
                <div className="live-autopub-title">
                  <ShieldCheck size={14} />
                  <span>Campaign Brief, Watermark & Visual Checker</span>
                </div>
                <div className="live-campaign-actions">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={openingChrome || !engineReady}
                    onClick={() => void handleOpenCampaignChrome()}
                  >
                    {openingChrome ? <Loader2 size={12} className="spin" /> : <Globe size={12} />}
                    <span>{browserStatus?.running ? "Chrome open" : "Open Chrome"}</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={importingCampaign || !engineReady}
                    onClick={() => void handleImportCampaignFromChrome()}
                  >
                    {importingCampaign ? <Loader2 size={12} className="spin" /> : <Download size={12} />}
                    <span>{importingCampaign ? "Importing..." : "Import open tab"}</span>
                  </button>
                </div>
              </div>

              {campaigns.length > 0 ? (
                <div className="live-campaign-pills">
                  {campaigns.map((camp) => {
                    const active = selectedCampaignId === camp.id;
                    return (
                      <div key={camp.id} className={`live-camp-chip${active ? " active" : ""}`}>
                        <button
                          type="button"
                          className="live-camp-chip-btn"
                          onClick={() => applyCampaignPreset(active ? null : camp)}
                        >
                          <span>{camp.title}</span>
                          {camp.cpm_summary && <small>{camp.cpm_summary}</small>}
                        </button>
                        <button
                          type="button"
                          className="live-camp-chip-del"
                          aria-label={`Remove ${camp.title}`}
                          onClick={() => void handleDeleteCampaign(camp.id)}
                        >
                          <X size={11} />
                        </button>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="live-autopub-empty">
                  Optional: select or import a Content Rewards campaign to auto-apply its watermark, required hashtags, and rules to every VOD clip.
                </div>
              )}

              {selectedCampaign && (
                <div className="live-campaign-details">
                  <div className="live-campaign-rules-row">
                    {selectedCampaign.qualifies.length > 0 && (
                      <div className="live-campaign-rule-col">
                        <span className="form-label">Qualifies</span>
                        <ul>
                          {selectedCampaign.qualifies.slice(0, 4).map((r, i) => (
                            <li key={i}>{r}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {selectedCampaign.disqualifies.length > 0 && (
                      <div className="live-campaign-rule-col reject">
                        <span className="form-label">Must avoid</span>
                        <ul>
                          {selectedCampaign.disqualifies.slice(0, 4).map((r, i) => (
                            <li key={i}>{r}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                  <div className="live-campaign-footer">
                    <div className="live-sub-toggle">
                      <span className="form-label">Gemini visual rule check (3 frames/clip)</span>
                      <button
                        type="button"
                        role="switch"
                        aria-checked={visualRuleCheck}
                        aria-label="Gemini visual rule check"
                        className="toggle-switch"
                        onClick={() => setVisualRuleCheck((v) => !v)}
                      >
                        <span className="toggle-thumb" />
                      </button>
                    </div>
                    {selectedCampaign.watermark_name && (
                      <span className="live-meta-chip autopub" title={selectedCampaign.watermark_path || ""}>
                        <CheckCircle2 size={11} />
                        <span>Watermark: {selectedCampaign.watermark_name} (auto-overlay)</span>
                      </span>
                    )}
                    {selectedCampaign.required_hashtags && selectedCampaign.required_hashtags.length > 0 && (
                      <span className="live-meta-chip">
                        <span>Required: {selectedCampaign.required_hashtags.join(" ")}</span>
                      </span>
                    )}
                  </div>
                </div>
              )}
            </div>

            <div className="options-grid">
              <div className="option-box">
                <span className="form-label">Output framing</span>
                <div className="choice-pills">
                  <button
                    type="button"
                    className={`choice-pill${aspectRatio === "9:16" ? " active" : ""}`}
                    onClick={() => setAspectRatio("9:16")}
                  >
                    9:16 vertical
                  </button>
                  <button
                    type="button"
                    className={`choice-pill${aspectRatio === "gaming_split" ? " active" : ""}`}
                    onClick={() => setAspectRatio("gaming_split")}
                  >
                    Gaming split
                  </button>
                  <button
                    type="button"
                    className={`choice-pill${aspectRatio === "original" ? " active" : ""}`}
                    onClick={() => setAspectRatio("original")}
                  >
                    Original
                  </button>
                </div>
                <span className="form-hint">
                  {aspectRatio === "9:16"
                    ? "Active speaker tracking with adaptive multi-speaker splits."
                    : aspectRatio === "gaming_split"
                      ? "Auto-detects the streamer facecam for the top panel and stacks gameplay underneath."
                      : "Keeps source framing and resolution intact."}
                </span>
              </div>

              <div className="option-box">
                <span className="form-label">Clip selection</span>
                <div className="choice-pills">
                  <button
                    type="button"
                    className={`choice-pill${clipVideo ? " active" : ""}`}
                    onClick={() => setClipVideo(true)}
                  >
                    Viral clips
                  </button>
                  <button
                    type="button"
                    className={`choice-pill${!clipVideo ? " active" : ""}`}
                    onClick={() => setClipVideo(false)}
                  >
                    Full video
                  </button>
                </div>
                <span className="form-hint">
                  {clipVideo
                    ? "Automatically finds and scores top 20-45s retention hooks."
                    : "Processes the entire timeline as one continuous render."}
                </span>
              </div>
            </div>

            {clipVideo && (
              <div className="toggle-row">
                <div>
                  <div className="form-label">Number of clips</div>
                  <div className="form-hint">
                    {autoClipCount
                      ? "Auto-extracts every high-scoring viral moment (and scans 2h-24h streams without downloading the whole file)."
                      : "Choose how many top-ranked clips to generate (1 to 10)."}
                  </div>
                </div>
                <div className="clip-count-controls">
                  <div className="clip-count-presets" role="group" aria-label="Clip count presets">
                    <button
                      type="button"
                      className={`count-preset-pill${autoClipCount ? " active" : ""}`}
                      onClick={() => setAutoClipCount(true)}
                    >
                      Auto
                    </button>
                    {[1, 2, 3, 5, 8, 10].map((preset) => (
                      <button
                        key={preset}
                        type="button"
                        className={`count-preset-pill${!autoClipCount && numClips === preset ? " active" : ""}`}
                        onClick={() => {
                          setAutoClipCount(false);
                          setNumClips(preset);
                        }}
                      >
                        {preset}
                      </button>
                    ))}
                  </div>
                  {!autoClipCount && (
                    <div className="count-stepper">
                      <button
                        type="button"
                        className="stepper-btn"
                        aria-label="Decrease clip count"
                        disabled={numClips <= 1}
                        onClick={() => setNumClips((n) => Math.max(1, n - 1))}
                      >
                        <Minus size={13} />
                      </button>
                      <span className="stepper-value" aria-live="polite">
                        {numClips}
                      </span>
                      <button
                        type="button"
                        className="stepper-btn"
                        aria-label="Increase clip count"
                        disabled={numClips >= 10}
                        onClick={() => setNumClips((n) => Math.min(10, n + 1))}
                      >
                        <Plus size={13} />
                      </button>
                    </div>
                  )}
                </div>
              </div>
            )}

            <div className="toggle-row">
              <div>
                <div className="form-label">Burn word-synced kinetic subtitles</div>
                <div className="form-hint">
                  Automatically anchors subtitles to the dividing seam in split-screen shots.
                </div>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={burnSubtitles}
                aria-label="Burn word-synced kinetic subtitles"
                className="toggle-switch"
                onClick={() => setBurnSubtitles((v) => !v)}
              >
                <span className="toggle-thumb" />
              </button>
            </div>

            <div className="toggle-row">
              <div>
                <div className="form-label">Auto-publish finished clips</div>
                <div className="form-hint">
                  Automatically upload qualifying clips to your connected social accounts before moving files to Google Drive.
                </div>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={autoPublish}
                aria-label="Auto-publish finished clips to connected social accounts"
                className="toggle-switch"
                onClick={() => setAutoPublish((v) => !v)}
              >
                <span className="toggle-thumb" />
              </button>
            </div>

            {autoPublish && (
              <div className="live-autopub-box">
                <div className="live-autopub-head">
                  <div className="live-autopub-title">
                    <Send size={13} />
                    <span>VOD Auto-Publish Settings</span>
                  </div>
                  <button
                    type="button"
                    className="live-autopub-link"
                    onClick={onOpenSocialSettings}
                  >
                    Manage connected accounts
                  </button>
                </div>

                {connectedPlatforms.length === 0 ? (
                  <div className="live-autopub-empty">
                    No social accounts connected yet.{" "}
                    <button
                      type="button"
                      className="live-autopub-link"
                      onClick={onOpenSocialSettings}
                    >
                      Connect YouTube, Instagram, TikTok, or X in Settings
                    </button>{" "}
                    to enable automatic uploading.
                  </div>
                ) : (
                  <>
                    <div className="option-box">
                      <span className="form-label">Auto-post to platforms</span>
                      <div className="choice-pills">
                        {ALL_PLATFORMS.map((plat) => {
                          const acct = socialStatus?.platforms?.[plat];
                          const isConn = Boolean(acct?.connected);
                          const isSel = autoPubPlatforms.includes(plat);
                          return (
                            <button
                              key={plat}
                              type="button"
                              disabled={!isConn}
                              className={`choice-pill${isSel ? " active" : ""}${!isConn ? " disabled" : ""}`}
                              onClick={() => isConn && toggleAutoPubPlatform(plat)}
                            >
                              {PLATFORM_LABELS[plat]}
                              {isConn && acct?.username ? ` (${acct.username})` : ""}
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    <div className="live-autopub-grid">
                      <div className="option-box">
                        <span className="form-label">Min auto-publish score</span>
                        <div className="choice-pills">
                          {[75, 80, 85, 90].map((sc) => (
                            <button
                              key={sc}
                              type="button"
                              className={`choice-pill${autoPubMinScore === sc ? " active" : ""}`}
                              onClick={() => setAutoPubMinScore(sc)}
                            >
                              {sc}+
                            </button>
                          ))}
                        </div>
                      </div>

                      {autoPubPlatforms.includes("youtube") && (
                        <div className="option-box">
                          <span className="form-label">YouTube visibility</span>
                          <div className="choice-pills">
                            {(
                              [
                                ["unlisted", "Unlisted"],
                                ["public", "Public"],
                                ["private", "Private"],
                              ] as const
                            ).map(([val, label]) => (
                              <button
                                key={val}
                                type="button"
                                className={`choice-pill${autoPubPrivacy === val ? " active" : ""}`}
                                onClick={() => setAutoPubPrivacy(val)}
                              >
                                {label}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </>
                )}
              </div>
            )}

            {clipVideo && (
              <div className="form-field">
                <label htmlFor="focus-input" className="form-label">
                  Topic or moment focus (optional)
                </label>
                <input
                  id="focus-input"
                  type="text"
                  className="text-input"
                  placeholder="e.g., pricing strategy, funny banter, or founder backstory"
                  value={userFocus}
                  onChange={(e) => setUserFocus(e.target.value)}
                />
                <span className="form-hint">
                  Steers hook selection toward a specific theme or quote.
                </span>
              </div>
            )}

            {errorMsg && (
              <div className="inline-banner error" style={{ margin: 0 }}>
                <span>{errorMsg}</span>
              </div>
            )}

            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                paddingTop: "4px",
              }}
            >
              <span className="form-hint" style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
                <Link2 size={13} />
                <span>Saved automatically to your Library</span>
              </span>

              <button
                type="submit"
                className="btn btn-primary"
                disabled={submitting || !engineReady}
              >
                <Sparkles size={15} />
                <span>{submitting ? "Queueing job..." : "Start processing"}</span>
              </button>
            </div>
          </form>
        </div>
      </div>
    </>
  );
}
