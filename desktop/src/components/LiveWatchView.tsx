import { useEffect, useState } from "react";
import {
  Activity,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Compass,
  Download,
  ExternalLink,
  Eye,
  Globe,
  Loader2,
  Lock,
  MessageSquare,
  Radio,
  RefreshCw,
  RotateCcw,
  Scissors,
  Search,
  Send,
  ShieldCheck,
  Square,
  Trash2,
  Volume2,
  X,
  Zap,
} from "lucide-react";
import {
  deleteCampaign,
  discoverLiveStreams,
  fetchCampaignBrowserStatus,
  fetchCampaigns,
  importCampaignFromBrowser,
  openCampaignBrowser,
  resolveMediaUrl,
} from "../lib/api";
import type {
  CampaignBrowserStatus,
  CampaignPreset,
  DiscoveredLiveStream,
  LiveSessionCreatePayload,
  LiveSparkPoint,
  LiveWatchSession,
  SocialPlatformKey,
  SocialStatusResponse,
} from "../types";

const DISCOVER_PRESETS = ["GTA 6", "GTA V RP", "Fortnite", "Just Chatting", "Minecraft"] as const;
const LIVE_PREFS_STORAGE_KEY = "clippedai_live_watch_prefs_v1";

interface SavedLiveWatchPrefs {
  aspectRatio?: "gaming_split" | "9:16" | "original";
  sensitivity?: "low" | "medium" | "high";
  burnSubtitles?: boolean;
  cooldownSeconds?: number;
  minAiScore?: number;
  userFocus?: string;
  autoPublish?: boolean;
  autoPubPlatforms?: SocialPlatformKey[];
  autoPubMinScore?: number;
  autoPubPrivacy?: "public" | "unlisted" | "private";
  autoPubMaxPerHour?: number;
  selectedCampaignId?: string | null;
  visualRuleCheck?: boolean;
  discoverQuery?: string;
  discoverPlatform?: "all" | "twitch" | "youtube";
  discoverLanguage?: "en" | "all";
  discoverMinViewers?: number;
}

function loadSavedLivePrefs(): SavedLiveWatchPrefs {
  try {
    const raw = window.localStorage.getItem(LIVE_PREFS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? (parsed as SavedLiveWatchPrefs) : {};
  } catch {
    return {};
  }
}

function formatViewers(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

const PLATFORM_LABELS: Record<SocialPlatformKey, string> = {
  youtube: "YouTube Shorts",
  instagram: "Instagram Reels",
  tiktok: "TikTok (Draft)",
  x: "X",
};

const ALL_PLATFORMS: SocialPlatformKey[] = ["youtube", "instagram", "tiktok", "x"];

interface LiveWatchViewProps {
  sessions: LiveWatchSession[];
  engineReady: boolean;
  socialStatus: SocialStatusResponse | null;
  onOpenSocialSettings: () => void;
  onStartSession: (payload: LiveSessionCreatePayload) => Promise<void>;
  onStopSession: (sessionId: string) => Promise<void>;
  onManualClip: (sessionId: string) => Promise<void>;
  onResetFacecam: (sessionId: string) => Promise<void>;
  onDeleteSession: (sessionId: string) => Promise<void>;
  onOpenProject: (slug: string) => void;
}

function HypeSparkline({
  points,
  threshold,
}: {
  points: LiveSparkPoint[];
  threshold: number;
}) {
  const width = 320;
  const height = 64;
  const pad = 4;

  const toCoords = (vals: number[]) => {
    if (vals.length === 0) return "";
    const step = vals.length > 1 ? (width - pad * 2) / (vals.length - 1) : 0;
    return vals
      .map((v, i) => {
        const x = pad + i * step;
        const clamped = Math.max(0, Math.min(100, v));
        const y = height - pad - (clamped / 100) * (height - pad * 2);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  };

  const threshY = height - pad - (Math.max(0, Math.min(100, threshold)) / 100) * (height - pad * 2);
  const fusedCoords = toCoords(points.map((p) => p.fused));
  const chatCoords = toCoords(points.map((p) => p.chat));
  const audioCoords = toCoords(points.map((p) => p.audio));

  return (
    <div className="live-sparkline-wrap" aria-label="Live hype activity chart">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="live-sparkline-svg"
        preserveAspectRatio="none"
      >
        <line
          x1={pad}
          y1={threshY}
          x2={width - pad}
          y2={threshY}
          stroke="#d4d4d8"
          strokeWidth="1"
          strokeDasharray="3 3"
        />
        {points.length > 1 && (
          <>
            <polyline
              fill="none"
              stroke="#93c5fd"
              strokeWidth="1.2"
              points={chatCoords}
            />
            <polyline
              fill="none"
              stroke="#fca5a5"
              strokeWidth="1.2"
              points={audioCoords}
            />
            <polyline
              fill="none"
              stroke="#111111"
              strokeWidth="2"
              strokeLinejoin="round"
              strokeLinecap="round"
              points={fusedCoords}
            />
          </>
        )}
      </svg>
      <div className="live-sparkline-legend">
        <span><i className="dot-fused" /> Fused</span>
        <span><i className="dot-chat" /> Chat</span>
        <span><i className="dot-audio" /> Audio</span>
        <span className="legend-thresh">Trigger {Math.round(threshold)}</span>
      </div>
    </div>
  );
}

export function LiveWatchView({
  sessions,
  engineReady,
  socialStatus,
  onOpenSocialSettings,
  onStartSession,
  onStopSession,
  onManualClip,
  onResetFacecam,
  onDeleteSession,
  onOpenProject,
}: LiveWatchViewProps) {
  const [savedPrefs] = useState<SavedLiveWatchPrefs>(() => loadSavedLivePrefs());
  const [url, setUrl] = useState("");
  const [aspectRatio, setAspectRatio] = useState<"gaming_split" | "9:16" | "original">(
    savedPrefs.aspectRatio ?? "gaming_split"
  );
  const [sensitivity, setSensitivity] = useState<"low" | "medium" | "high">(
    savedPrefs.sensitivity ?? "high"
  );
  const [burnSubtitles, setBurnSubtitles] = useState(savedPrefs.burnSubtitles ?? true);
  const [cooldownSeconds, setCooldownSeconds] = useState(savedPrefs.cooldownSeconds ?? 75);
  const [minAiScore, setMinAiScore] = useState(savedPrefs.minAiScore ?? 80);
  const [userFocus, setUserFocus] = useState(savedPrefs.userFocus ?? "");
  const [autoPublish, setAutoPublish] = useState(savedPrefs.autoPublish ?? true);
  const [autoPubPlatforms, setAutoPubPlatforms] = useState<SocialPlatformKey[]>(
    savedPrefs.autoPubPlatforms ?? []
  );
  const [autoPubMinScore, setAutoPubMinScore] = useState(savedPrefs.autoPubMinScore ?? 85);
  const [autoPubPrivacy, setAutoPubPrivacy] = useState<"public" | "unlisted" | "private">(
    savedPrefs.autoPubPrivacy ?? "public"
  );
  const [autoPubMaxPerHour, setAutoPubMaxPerHour] = useState(savedPrefs.autoPubMaxPerHour ?? 4);
  const [campaigns, setCampaigns] = useState<CampaignPreset[]>([]);
  const [selectedCampaignId, setSelectedCampaignId] = useState<string | null>(
    savedPrefs.selectedCampaignId ?? null
  );
  const [hasExplicitCampaignPref, setHasExplicitCampaignPref] = useState<boolean>(
    savedPrefs.selectedCampaignId !== undefined
  );
  const [visualRuleCheck, setVisualRuleCheck] = useState(savedPrefs.visualRuleCheck ?? true);
  const [browserStatus, setBrowserStatus] = useState<CampaignBrowserStatus | null>(null);
  const [openingChrome, setOpeningChrome] = useState(false);
  const [importingCampaign, setImportingCampaign] = useState(false);
  const [starting, setStarting] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Discover Top Live Streams state
  const [discoverOpen, setDiscoverOpen] = useState(true);
  const [discoverQuery, setDiscoverQuery] = useState(savedPrefs.discoverQuery ?? "GTA 6");
  const [discoverInput, setDiscoverInput] = useState(savedPrefs.discoverQuery ?? "GTA 6");
  const [discoverPlatform, setDiscoverPlatform] = useState<"all" | "twitch" | "youtube">(
    savedPrefs.discoverPlatform ?? "all"
  );
  const [discoverLanguage, setDiscoverLanguage] = useState<"en" | "all">(
    savedPrefs.discoverLanguage ?? "en"
  );
  const [discoverMinViewers, setDiscoverMinViewers] = useState<number>(
    savedPrefs.discoverMinViewers ?? 3000
  );
  const [discoveredStreams, setDiscoveredStreams] = useState<DiscoveredLiveStream[]>([]);
  const [discoverTotalViewers, setDiscoverTotalViewers] = useState<number>(0);
  const [discoverLoading, setDiscoverLoading] = useState(false);
  const [discoverError, setDiscoverError] = useState<string | null>(null);
  const [startingStreamId, setStartingStreamId] = useState<string | null>(null);

  const selectedCampaign = campaigns.find((c) => c.id === selectedCampaignId) || null;

  // Persist Live Watch defaults automatically whenever any setting changes
  useEffect(() => {
    try {
      const next: SavedLiveWatchPrefs = {
        aspectRatio,
        sensitivity,
        burnSubtitles,
        cooldownSeconds,
        minAiScore,
        userFocus,
        autoPublish,
        autoPubPlatforms,
        autoPubMinScore,
        autoPubPrivacy,
        autoPubMaxPerHour,
        selectedCampaignId: hasExplicitCampaignPref ? selectedCampaignId : undefined,
        visualRuleCheck,
        discoverQuery,
        discoverPlatform,
        discoverLanguage,
        discoverMinViewers,
      };
      window.localStorage.setItem(LIVE_PREFS_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore storage errors
    }
  }, [
    aspectRatio,
    sensitivity,
    burnSubtitles,
    cooldownSeconds,
    minAiScore,
    userFocus,
    autoPublish,
    autoPubPlatforms,
    autoPubMinScore,
    autoPubPrivacy,
    autoPubMaxPerHour,
    selectedCampaignId,
    hasExplicitCampaignPref,
    visualRuleCheck,
    discoverQuery,
    discoverPlatform,
    discoverLanguage,
    discoverMinViewers,
  ]);

  const loadDiscoveredStreams = async (opts?: {
    query?: string;
    platform?: "all" | "twitch" | "youtube";
    language?: "en" | "all";
    minViewers?: number;
    refresh?: boolean;
  }) => {
    if (!engineReady) return;
    const q = (opts?.query ?? discoverQuery).trim() || "GTA 6";
    const plat = opts?.platform ?? discoverPlatform;
    const lang = opts?.language ?? discoverLanguage;
    const minV = opts?.minViewers ?? discoverMinViewers;
    setDiscoverLoading(true);
    setDiscoverError(null);
    try {
      const res = await discoverLiveStreams({
        query: q,
        platform: plat,
        language: lang,
        min_viewers: minV,
        limit: 24,
        refresh: Boolean(opts?.refresh),
      });
      setDiscoveredStreams(res.streams || []);
      setDiscoverTotalViewers(res.twitch_total_viewers || 0);
    } catch (err) {
      setDiscoverError(err instanceof Error ? err.message : "Could not load live streams.");
    } finally {
      setDiscoverLoading(false);
    }
  };

  useEffect(() => {
    if (!engineReady) return;
    void loadDiscoveredStreams();
  }, [engineReady, discoverQuery, discoverPlatform, discoverLanguage, discoverMinViewers]);

  useEffect(() => {
    if (!engineReady) return;
    void fetchCampaigns()
      .then((res) => {
        const list = res.campaigns || [];
        setCampaigns(list);
        if (list.length > 0) {
          // Auto-select saved campaign (or the first imported campaign by default)
          const match = selectedCampaignId ? list.find((c) => c.id === selectedCampaignId) : null;
          const target = match || (!hasExplicitCampaignPref ? list[0] : null);
          if (target) {
            setSelectedCampaignId(target.id);
            setHasExplicitCampaignPref(true);
            if (!userFocus.trim() && target.focus_prompt) {
              setUserFocus(target.focus_prompt);
            }
          }
        }
      })
      .catch(() => {});
    void fetchCampaignBrowserStatus()
      .then(setBrowserStatus)
      .catch(() => {});
  }, [engineReady]);

  // Auto-sync campaigns imported directly from the floating "Import to ClippedAI" button inside Chrome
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
              if (newest.reference_url) setUrl(newest.reference_url);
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
    setHasExplicitCampaignPref(true);
    if (!camp) {
      setSelectedCampaignId(null);
      return;
    }
    setSelectedCampaignId(camp.id);
    if (camp.reference_url && !url.trim()) {
      setUrl(camp.reference_url);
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
      setSelectedCampaignId(imported.id);
      if (imported.reference_url) {
        setUrl(imported.reference_url);
      }
      if (imported.focus_prompt) {
        setUserFocus(imported.focus_prompt);
      }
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
      if (selectedCampaignId === id) {
        setSelectedCampaignId(null);
      }
    } catch {
      // ignore
    }
  };

  const connectedPlatforms: SocialPlatformKey[] = ALL_PLATFORMS.filter(
    (p) => socialStatus?.platforms?.[p]?.connected
  );

  // Auto-select connected social platforms out of the box when Auto-Publish is enabled
  useEffect(() => {
    if (autoPublish && autoPubPlatforms.length === 0 && connectedPlatforms.length > 0) {
      setAutoPubPlatforms(connectedPlatforms);
    }
  }, [autoPublish, socialStatus]);

  const handleToggleAutoPublish = () => {
    setAutoPublish((prev) => {
      const next = !prev;
      if (next && autoPubPlatforms.length === 0 && connectedPlatforms.length > 0) {
        setAutoPubPlatforms([...connectedPlatforms]);
      }
      return next;
    });
  };

  const toggleAutoPubPlatform = (plat: SocialPlatformKey) => {
    setAutoPubPlatforms((prev) =>
      prev.includes(plat) ? prev.filter((p) => p !== plat) : [...prev, plat]
    );
  };

  const launchStreamWithCurrentSettings = async (targetUrl: string) => {
    if (autoPublish && connectedPlatforms.length > 0 && autoPubPlatforms.length === 0) {
      setErrorMsg("Select at least one connected social account for Auto-Publish, or turn Auto-Publish off.");
      return false;
    }
    setErrorMsg(null);
    await onStartSession({
      url: targetUrl,
      aspect_ratio: aspectRatio,
      sensitivity,
      burn_subtitles: burnSubtitles,
      cooldown_seconds: cooldownSeconds,
      min_ai_score: minAiScore,
      user_focus: userFocus.trim() || undefined,
      auto_publish: autoPublish && autoPubPlatforms.length > 0,
      auto_publish_platforms: autoPublish ? autoPubPlatforms : [],
      auto_publish_min_score: autoPubMinScore,
      auto_publish_privacy: autoPubPrivacy,
      auto_publish_max_per_hour: autoPubMaxPerHour,
      campaign_id: selectedCampaignId || undefined,
      visual_rule_check: selectedCampaignId ? visualRuleCheck : false,
    });
    return true;
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = url.trim();
    if (!cleaned || !engineReady) return;
    setStarting(true);
    try {
      const ok = await launchStreamWithCurrentSettings(cleaned);
      if (ok) setUrl("");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not start Live Watch.");
    } finally {
      setStarting(false);
    }
  };

  const handleWatchDiscovered = async (stream: DiscoveredLiveStream) => {
    if (!engineReady || startingStreamId) return;
    setStartingStreamId(stream.id);
    try {
      await launchStreamWithCurrentSettings(stream.url);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : `Could not start watching ${stream.channel}.`);
    } finally {
      setStartingStreamId(null);
    }
  };

  const isStreamAlreadyWatched = (stream: DiscoveredLiveStream) => {
    const target = stream.url.toLowerCase().replace(/\/$/, "");
    const targetChan = stream.channel.toLowerCase();
    return sessions.some((s) => {
      if (s.status !== "watching" && s.status !== "clipping") return false;
      const su = (s.url || "").toLowerCase().replace(/\/$/, "");
      if (su === target) return true;
      if (stream.platform === "twitch" && s.platform === "twitch" && s.channel.toLowerCase() === targetChan) {
        return true;
      }
      return false;
    });
  };

  const runAction = async (id: string, fn: () => Promise<void>) => {
    setBusyId(id);
    try {
      await fn();
    } finally {
      setBusyId(null);
    }
  };

  const activeCount = sessions.filter(
    (s) => s.status === "watching" || s.status === "clipping"
  ).length;

  return (
    <>
      <header className="workspace-header">
        <div className="header-left">
          <h1 className="header-title">Live Watch</h1>
          <span className="header-subtitle">
            {activeCount > 0
              ? `Monitoring ${activeCount} live stream${activeCount === 1 ? "" : "s"} in real time`
              : "Auto-clip Twitch & YouTube Live moments as they happen"}
          </span>
        </div>
      </header>

      <div className="workspace-body scroller">
        <div className="live-layout">
          <form className="live-launcher-card" onSubmit={(e) => void handleSubmit(e)}>
            <div className="live-launcher-head">
              <div>
                <h2 className="live-section-title">Monitor a live stream</h2>
                <p className="live-section-sub">
                  3-layer trigger: unique-chatter velocity + audio spikes + anti-spam filters + fast AI Gate.
                </p>
              </div>
            </div>

            <div className="live-url-row">
              <input
                type="text"
                className="text-input"
                placeholder="https://twitch.tv/ishowspeed  or  https://youtube.com/@channel/live"
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                disabled={starting || !engineReady}
              />
              <button
                type="submit"
                className="btn btn-primary"
                disabled={starting || !engineReady || !url.trim()}
              >
                {starting ? (
                  <>
                    <Loader2 size={14} className="spin" />
                    <span>Connecting...</span>
                  </>
                ) : (
                  <>
                    <Radio size={14} />
                    <span>Start watching</span>
                  </>
                )}
              </button>
            </div>

            {errorMsg && <div className="live-error-inline">{errorMsg}</div>}

            <div className="live-campaign-box">
              <div className="live-campaign-head">
                <div className="live-autopub-title">
                  <ShieldCheck size={14} />
                  <span>Campaign Brief & Visual Rule Checker</span>
                </div>
                <div className="live-campaign-actions">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={openingChrome || !engineReady}
                    onClick={() => void handleOpenCampaignChrome()}
                    title="Opens a dedicated Chrome window with a saved ClippedAI login profile"
                  >
                    {openingChrome ? <Loader2 size={12} className="spin" /> : <Globe size={12} />}
                    <span>{browserStatus?.running ? "Chrome open" : "Open Chrome"}</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={importingCampaign || !engineReady}
                    onClick={() => void handleImportCampaignFromChrome()}
                    title="Reads the open Content Rewards campaign tab in Chrome and extracts rules + stream link"
                  >
                    {importingCampaign ? (
                      <Loader2 size={12} className="spin" />
                    ) : (
                      <Download size={12} />
                    )}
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
                  Click <strong>Open Chrome</strong> once to sign into Content Rewards, open any campaign page, then click <strong>Import open tab</strong> to auto-fill stream links & visual rules.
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
                <span className="form-label">Framing</span>
                <div className="choice-pills">
                  {(
                    [
                      ["gaming_split", "Gaming split"],
                      ["9:16", "9:16 vertical"],
                      ["original", "Original"],
                    ] as const
                  ).map(([val, label]) => (
                    <button
                      key={val}
                      type="button"
                      className={`choice-pill${aspectRatio === val ? " active" : ""}`}
                      onClick={() => setAspectRatio(val)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="option-box">
                <span className="form-label">Trigger sensitivity</span>
                <div className="choice-pills">
                  {(
                    [
                      ["low", "Low (70)"],
                      ["medium", "Medium (55)"],
                      ["high", "High (42)"],
                    ] as const
                  ).map(([val, label]) => (
                    <button
                      key={val}
                      type="button"
                      className={`choice-pill${sensitivity === val ? " active" : ""}`}
                      onClick={() => setSensitivity(val)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="option-box">
                <span className="form-label">Clip cooldown</span>
                <div className="choice-pills">
                  {[45, 75, 120].map((sec) => (
                    <button
                      key={sec}
                      type="button"
                      className={`choice-pill${cooldownSeconds === sec ? " active" : ""}`}
                      onClick={() => setCooldownSeconds(sec)}
                    >
                      {sec}s
                    </button>
                  ))}
                </div>
              </div>

              <div className="option-box">
                <span className="form-label">AI Gate min score</span>
                <div className="choice-pills">
                  {[65, 72, 80].map((sc) => (
                    <button
                      key={sc}
                      type="button"
                      className={`choice-pill${minAiScore === sc ? " active" : ""}`}
                      onClick={() => setMinAiScore(sc)}
                    >
                      {sc}/100
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="live-launcher-footer">
              <input
                type="text"
                className="text-input live-focus-input"
                placeholder="Optional focus (e.g. GTA 6 glitches, cop chases, funny fails)"
                value={userFocus}
                onChange={(e) => setUserFocus(e.target.value)}
                disabled={starting}
              />
              <div className="live-sub-toggle">
                <span className="form-label">Burn captions</span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={burnSubtitles}
                  aria-label="Burn captions"
                  className="toggle-switch"
                  onClick={() => setBurnSubtitles((v) => !v)}
                >
                  <span className="toggle-thumb" />
                </button>
              </div>
              <div className="live-sub-toggle">
                <span className="form-label">Auto-publish</span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={autoPublish}
                  aria-label="Auto-publish clips to connected social accounts"
                  className="toggle-switch"
                  onClick={handleToggleAutoPublish}
                >
                  <span className="toggle-thumb" />
                </button>
              </div>
            </div>

            {autoPublish && (
              <div className="live-autopub-box">
                <div className="live-autopub-head">
                  <div className="live-autopub-title">
                    <Send size={13} />
                    <span>Auto-Publish Guardrails</span>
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
                              title={
                                isConn
                                  ? `Connected as ${acct?.username || acct?.display_name || plat}`
                                  : `Connect ${PLATFORM_LABELS[plat]} in Settings -> Social Accounts`
                              }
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

                      <div className="option-box">
                        <span className="form-label">Hourly upload cap</span>
                        <div className="choice-pills">
                          {[2, 4, 6, 10].map((cap) => (
                            <button
                              key={cap}
                              type="button"
                              className={`choice-pill${autoPubMaxPerHour === cap ? " active" : ""}`}
                              onClick={() => setAutoPubMaxPerHour(cap)}
                            >
                              {cap}/hr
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
          </form>

          <section className="live-discover-card">
            <div className="live-discover-head">
              <button
                type="button"
                className="live-discover-toggle"
                onClick={() => setDiscoverOpen((v) => !v)}
              >
                <Compass size={15} />
                <span className="live-discover-title">Discover Top Live Streams</span>
                {discoverTotalViewers > 0 && (
                  <span className="live-discover-stat">
                    {formatViewers(discoverTotalViewers)} watching {discoverQuery}
                  </span>
                )}
                {discoverOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
              </button>
              <div className="live-discover-head-actions">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={discoverLoading || !engineReady}
                  onClick={() => void loadDiscoveredStreams({ refresh: true })}
                  title="Refresh live streams right now"
                >
                  <RefreshCw size={12} className={discoverLoading ? "spin" : ""} />
                  <span>Refresh</span>
                </button>
              </div>
            </div>

            {discoverOpen && (
              <div className="live-discover-body">
                <div className="live-discover-toolbar">
                  <div className="live-discover-presets">
                    {DISCOVER_PRESETS.map((preset) => (
                      <button
                        key={preset}
                        type="button"
                        className={`choice-pill${discoverQuery.toLowerCase() === preset.toLowerCase() ? " active" : ""}`}
                        onClick={() => {
                          setDiscoverInput(preset);
                          setDiscoverQuery(preset);
                        }}
                      >
                        {preset}
                      </button>
                    ))}
                  </div>

                  <form
                    className="live-discover-search"
                    onSubmit={(e) => {
                      e.preventDefault();
                      const q = discoverInput.trim();
                      if (q) setDiscoverQuery(q);
                    }}
                  >
                    <Search size={13} />
                    <input
                      type="text"
                      value={discoverInput}
                      onChange={(e) => setDiscoverInput(e.target.value)}
                      placeholder="Search any game or topic..."
                    />
                  </form>
                </div>

                <div className="live-discover-filters">
                  <div className="live-discover-filter-group">
                    <span className="form-label">Platform</span>
                    <div className="choice-pills">
                      {(
                        [
                          ["all", "All"],
                          ["twitch", "Twitch"],
                          ["youtube", "YouTube"],
                        ] as const
                      ).map(([val, label]) => (
                        <button
                          key={val}
                          type="button"
                          className={`choice-pill${discoverPlatform === val ? " active" : ""}`}
                          onClick={() => setDiscoverPlatform(val)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="live-discover-filter-group">
                    <span className="form-label">Min viewers</span>
                    <div className="choice-pills">
                      {(
                        [
                          [0, "Any"],
                          [1000, "1K+"],
                          [3000, "3K+"],
                          [10000, "10K+"],
                        ] as const
                      ).map(([val, label]) => (
                        <button
                          key={val}
                          type="button"
                          className={`choice-pill${discoverMinViewers === val ? " active" : ""}`}
                          onClick={() => setDiscoverMinViewers(val)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="live-discover-filter-group">
                    <span className="form-label">Language</span>
                    <div className="choice-pills">
                      {(
                        [
                          ["en", "English"],
                          ["all", "All"],
                        ] as const
                      ).map(([val, label]) => (
                        <button
                          key={val}
                          type="button"
                          className={`choice-pill${discoverLanguage === val ? " active" : ""}`}
                          onClick={() => setDiscoverLanguage(val)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {discoverError && <div className="live-error-inline">{discoverError}</div>}

                {discoverLoading && discoveredStreams.length === 0 ? (
                  <div className="live-discover-empty">
                    <Loader2 size={16} className="spin" />
                    <span>Scanning top live {discoverQuery} streams across Twitch &amp; YouTube...</span>
                  </div>
                ) : discoveredStreams.length === 0 ? (
                  <div className="live-discover-empty">
                    <span>
                      No live {discoverQuery} streams matched those filters. Try lowering Min viewers or switching Language to All.
                    </span>
                  </div>
                ) : (
                  <div className="live-discover-grid">
                    {discoveredStreams.map((stream) => {
                      const watching = isStreamAlreadyWatched(stream);
                      const isStartingThis = startingStreamId === stream.id;
                      return (
                        <div key={stream.id} className="live-discover-item">
                          <div className="live-discover-thumb">
                            {stream.thumbnail_url ? (
                              <img src={stream.thumbnail_url} alt={stream.channel} loading="lazy" />
                            ) : (
                              <div className="live-discover-thumb-placeholder">
                                <Radio size={20} />
                              </div>
                            )}
                            <span className={`live-discover-plat ${stream.platform}`}>
                              {stream.platform === "twitch" ? "Twitch" : "YouTube"}
                            </span>
                            <span className="live-discover-viewers">
                              <Eye size={11} />
                              <span>{formatViewers(stream.viewers)}</span>
                            </span>
                          </div>
                          <div className="live-discover-meta">
                            <div className="live-discover-channel" title={stream.channel}>
                              {stream.channel}
                            </div>
                            <div className="live-discover-stream-title" title={stream.title}>
                              {stream.title}
                            </div>
                            <div className="live-discover-item-actions">
                              <button
                                type="button"
                                className={`btn btn-sm ${watching ? "btn-secondary" : "btn-primary"}`}
                                disabled={watching || isStartingThis || !engineReady || Boolean(startingStreamId)}
                                onClick={() => void handleWatchDiscovered(stream)}
                              >
                                {isStartingThis ? (
                                  <>
                                    <Loader2 size={12} className="spin" />
                                    <span>Connecting...</span>
                                  </>
                                ) : watching ? (
                                  <>
                                    <CheckCircle2 size={12} />
                                    <span>Watching</span>
                                  </>
                                ) : (
                                  <>
                                    <Radio size={12} />
                                    <span>Start watching</span>
                                  </>
                                )}
                              </button>
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </section>

          {sessions.length === 0 ? (
            <div className="live-empty-card">
              <Radio size={24} strokeWidth={1.6} />
              <h3>No active live streams</h3>
              <p>
                Paste a live Twitch or YouTube stream above. ClippedAI keeps a rolling 3-minute
                buffer using near-zero CPU, watches chat + audio spikes, and drops ready-to-publish
                clips straight into your Library in ~10 seconds.
              </p>
            </div>
          ) : (
            <div className="live-sessions-list">
              {sessions.map((s) => {
                const isLive = s.status === "watching" || s.status === "clipping";
                const tel = s.telemetry;
                const isBusy = busyId === s.session_id;

                return (
                  <section key={s.session_id} className="live-session-card">
                    <div className="live-session-top">
                      <div className="live-session-meta">
                        <div className="live-session-badges">
                          <span className={`live-pill ${s.status}`}>
                            <span className="live-pill-dot" />
                            {s.status === "clipping"
                              ? "Clipping now..."
                              : s.status === "watching"
                                ? tel.warmup_remaining_s > 0
                                  ? `Warmup ${tel.warmup_remaining_s}s`
                                  : tel.wave_active
                                    ? "Hype wave peaking"
                                    : tel.is_static_screen
                                      ? "Static screen paused"
                                      : "Watching live"
                                : "Stopped"}
                          </span>
                          <span className="live-platform-tag">
                            {s.platform === "twitch" ? "Twitch" : "YouTube Live"}
                          </span>
                          <span className="live-meta-chip">
                            {s.aspect_ratio === "gaming_split" ? "Gaming split" : s.aspect_ratio}
                          </span>
                          {s.facecam_locked && (
                            <button
                              type="button"
                              className="live-meta-chip clickable"
                              onClick={() => void runAction(s.session_id, () => onResetFacecam(s.session_id))}
                              title="Facecam coordinates locked for instant rendering. Click to re-detect on next clip."
                            >
                              <Lock size={11} />
                              <span>Facecam locked</span>
                              <RotateCcw size={10} />
                            </button>
                          )}
                          {s.campaign_title && (
                            <span
                              className="live-meta-chip autopub"
                              title={s.visual_rule_check ? "Visual + transcript campaign rule check active" : "Campaign focus active"}
                            >
                              <ShieldCheck size={10} />
                              <span>{s.campaign_title}</span>
                            </span>
                          )}
                          {s.auto_publish && (s.auto_publish_platforms?.length || 0) > 0 && (
                            <span
                              className="live-meta-chip autopub"
                              title={`Auto-publishing clips scoring ${s.auto_publish_min_score ?? 85}+ (max ${s.auto_publish_max_per_hour ?? 4}/hr)`}
                            >
                              <Send size={10} />
                              <span>
                                Auto-publish:{" "}
                                {(s.auto_publish_platforms || [])
                                  .map((p) => p.charAt(0).toUpperCase() + p.slice(1))
                                  .join(", ")}{" "}
                                ({s.auto_publish_min_score ?? 85}+ · {s.auto_published_last_hour ?? 0}/
                                {s.auto_publish_max_per_hour ?? 4} hr)
                              </span>
                            </span>
                          )}
                        </div>
                        <h3 className="live-session-title">{s.title}</h3>
                        <div className="live-session-subline">
                          <span>@{s.channel}</span>
                          <span>·</span>
                          <span>{s.chat_status}</span>
                          <span>·</span>
                          <span>Buffer {Math.round(s.buffer_seconds)}s</span>
                        </div>
                      </div>

                      <div className="live-session-actions">
                        {isLive && (
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            disabled={isBusy || s.buffer_seconds < 12 || s.status === "clipping"}
                            onClick={() => void runAction(s.session_id, () => onManualClip(s.session_id))}
                            title="Manually clip the last 50 seconds right now"
                          >
                            <Scissors size={13} />
                            <span>Clip last 50s</span>
                          </button>
                        )}
                        {s.clips_count > 0 && (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => onOpenProject(s.project_slug)}
                          >
                            <ExternalLink size={13} />
                            <span>Open in Library ({s.clips_count})</span>
                          </button>
                        )}
                        {isLive ? (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            disabled={isBusy}
                            onClick={() => void runAction(s.session_id, () => onStopSession(s.session_id))}
                          >
                            <Square size={12} />
                            <span>Stop</span>
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            disabled={isBusy}
                            onClick={() => void runAction(s.session_id, () => onDeleteSession(s.session_id))}
                          >
                            <Trash2 size={13} />
                            <span>Remove</span>
                          </button>
                        )}
                      </div>
                    </div>

                    <div className="live-telemetry-row">
                      <div className="live-meters">
                        <div className="live-meter-item">
                          <div className="live-meter-label">
                            <span><Zap size={12} /> Fused hype</span>
                            <strong>{Math.round(tel.fused_score)} / {Math.round(tel.threshold)}</strong>
                          </div>
                          <div className="live-meter-track">
                            <div
                              className="live-meter-fill fused"
                              style={{ width: `${Math.min(100, tel.fused_score)}%` }}
                            />
                            <div
                              className="live-meter-thresh"
                              style={{ left: `${Math.min(100, tel.threshold)}%` }}
                            />
                          </div>
                        </div>

                        <div className="live-meter-item">
                          <div className="live-meter-label">
                            <span><MessageSquare size={12} /> Chat ({tel.unique_chatters_10s} users/10s · {tel.msgs_per_min}/min)</span>
                            <strong>{Math.round(tel.chat_score)}</strong>
                          </div>
                          <div className="live-meter-track">
                            <div
                              className="live-meter-fill chat"
                              style={{ width: `${Math.min(100, tel.chat_score)}%` }}
                            />
                          </div>
                        </div>

                        <div className="live-meter-item">
                          <div className="live-meter-label">
                            <span><Volume2 size={12} /> Audio ({tel.audio_rms_db.toFixed(0)} dB)</span>
                            <strong>{Math.round(tel.audio_score)}</strong>
                          </div>
                          <div className="live-meter-track">
                            <div
                              className="live-meter-fill audio"
                              style={{ width: `${Math.min(100, tel.audio_score)}%` }}
                            />
                          </div>
                        </div>
                      </div>

                      <HypeSparkline points={s.sparkline} threshold={tel.threshold} />
                    </div>

                    {s.clips.length > 0 && (
                      <div className="live-clips-strip">
                        <div className="live-strip-label">
                          Captured clips ({s.clips_count} saved · {s.candidates_rejected} filtered out by AI Gate)
                        </div>
                        <div className="live-clips-grid">
                          {s.clips.map((c) => (
                            <button
                              key={`${s.session_id}_${c.index}`}
                              type="button"
                              className="live-clip-pill"
                              onClick={() => onOpenProject(c.project_slug)}
                            >
                              {c.thumbnail_url && (
                                <img
                                  src={resolveMediaUrl(c.thumbnail_url)}
                                  alt=""
                                  className="live-clip-thumb"
                                />
                              )}
                              <div className="live-clip-info">
                                <div className="live-clip-title">{c.title}</div>
                                <div className="live-clip-sub">
                                  {c.virality_score}/100 · {Math.round(c.duration)}s · {c.trigger_reason}
                                </div>
                                {c.publications && c.publications.length > 0 && (
                                  <div className="live-clip-pubs">
                                    {c.publications.map((pub, pidx) => (
                                      <span key={pidx} className="live-clip-pub-badge">
                                        <CheckCircle2 size={10} />
                                        <span>
                                          {pub.platform.charAt(0).toUpperCase() + pub.platform.slice(1)}
                                        </span>
                                      </span>
                                    ))}
                                  </div>
                                )}
                              </div>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {s.events.length > 0 && (
                      <div className="live-events-log scroller">
                        {s.events.slice(-8).reverse().map((ev, idx) => (
                          <div key={idx} className={`live-event-row kind-${ev.kind}`}>
                            <span className="live-event-time">
                              {new Date(ev.timestamp).toLocaleTimeString([], {
                                hour: "2-digit",
                                minute: "2-digit",
                                second: "2-digit",
                              })}
                            </span>
                            <Activity size={11} />
                            <span>{ev.message}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </section>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </>
  );
}
