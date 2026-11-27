import { useEffect, useId, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronUp,
  Cloud,
  Copy,
  ExternalLink,
  Link2,
  RefreshCw,
  Trash2,
  Unlink,
  X,
} from "lucide-react";
import type {
  DesktopBackendInfo,
  GDriveStatus,
  SocialPlatformKey,
  SocialStatusResponse,
  SystemStatus,
} from "../types";
import {
  clearCacheBuckets,
  connectInstagramToken,
  disconnectGDrive,
  disconnectSocialAccount,
  fetchGDriveStatus,
  fetchSocialStatus,
  offloadAllToGDrive,
  saveSocialCredentials,
  startGDriveOAuth,
  startSocialOAuth,
  updateApiKeys,
  updateGDriveSettings,
} from "../lib/api";
import { attachClosedByFallback } from "../lib/dialog";
import { copyText, openExternalUrl } from "../lib/desktop";
import { formatBytes } from "../lib/format";

export type SettingsTab = "engine" | "social";

interface SettingsDialogProps {
  open: boolean;
  initialTab?: SettingsTab;
  systemStatus: SystemStatus | null;
  socialStatus: SocialStatusResponse | null;
  backendInfo: DesktopBackendInfo | null;
  onClose: () => void;
  onStatusUpdated: (status: SystemStatus) => void;
  onSocialUpdated: (social: SocialStatusResponse) => void;
  onRestartBackend: () => Promise<void>;
  onNotify: (text: string, tone?: "default" | "success" | "error") => void;
}

const KEY_FIELDS = [
  {
    key: "ASSEMBLYAI_KEY",
    label: "AssemblyAI API key",
    hint: "Required for speech transcription, speaker diarization, and word timestamps.",
  },
  {
    key: "GEMINI_API_KEY",
    label: "Gemini API key",
    hint: "Primary model for viral hook detection and psychological scoring.",
  },
  {
    key: "GROQ_KEY",
    label: "Groq API key",
    hint: "Tier 2 fast fallback for hook detection when Gemini is rate limited.",
  },
  {
    key: "OPENROUTER_KEY",
    label: "OpenRouter API key",
    hint: "Tier 3 fallback provider for hook analysis.",
  },
];

const CACHE_LABELS: Record<string, string> = {
  sources: "Downloaded source videos",
  audio: "Extracted mono audio tracks",
  transcripts: "AssemblyAI transcripts",
  virality: "Hook scoring cache",
  asd: "Active speaker tracking data",
};

const SOCIAL_PLATFORMS: Array<{
  key: SocialPlatformKey;
  name: string;
  idLabel: string;
  secretLabel: string;
  portalUrl: string;
  portalName: string;
  note: string;
}> = [
  {
    key: "youtube",
    name: "YouTube Shorts",
    idLabel: "Google OAuth Client ID",
    secretLabel: "Google OAuth Client Secret",
    portalUrl: "https://console.cloud.google.com/apis/credentials",
    portalName: "Google Cloud Console",
    note: "Enable YouTube Data API v3 and add the Redirect URI below to an OAuth Web Client.",
  },
  {
    key: "instagram",
    name: "Instagram Reels",
    idLabel: "Meta App ID",
    secretLabel: "Meta App Secret",
    portalUrl: "https://developers.facebook.com/apps/",
    portalName: "Meta for Developers",
    note: "Requires an Instagram Business account linked to a Facebook Page. You can connect via OAuth or paste a Meta Graph API User Access Token directly for Dev Mode.",
  },
  {
    key: "x",
    name: "X (Twitter)",
    idLabel: "X OAuth 2.0 Client ID",
    secretLabel: "X Client Secret (optional for PKCE public apps)",
    portalUrl: "https://developer.x.com/en/portal/dashboard",
    portalName: "X Developer Portal",
    note: "Enable OAuth 2.0 User authentication with Read and Write permissions and add the Redirect URI below.",
  },
  {
    key: "tiktok",
    name: "TikTok",
    idLabel: "TikTok Client Key",
    secretLabel: "TikTok Client Secret",
    portalUrl: "https://developers.tiktok.com/apps/",
    portalName: "TikTok for Developers",
    note: "Enable Content Posting API. Unaudited apps automatically work via TikTok Inbox Drafts (1-tap publish on mobile); set an HTTPS Redirect Base URL below for TikTok OAuth.",
  },
];

export function SettingsDialog({
  open,
  initialTab = "engine",
  systemStatus,
  socialStatus,
  backendInfo,
  onClose,
  onStatusUpdated,
  onSocialUpdated,
  onRestartBackend,
  onNotify,
}: SettingsDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();
  const pollTimerRef = useRef<number | null>(null);

  const [activeTab, setActiveTab] = useState<SettingsTab>(initialTab);
  const [draftKeys, setDraftKeys] = useState<Record<string, string>>({});
  const [savingKeys, setSavingKeys] = useState(false);
  const [clearingBucket, setClearingBucket] = useState<string | null>(null);
  const [restarting, setRestarting] = useState(false);

  // Social tab state
  const [expandedPlatform, setExpandedPlatform] = useState<SocialPlatformKey | null>(null);
  const [socialDrafts, setSocialDrafts] = useState<Record<string, string>>({});
  const [redirectBaseDraft, setRedirectBaseDraft] = useState("");
  const [igDirectToken, setIgDirectToken] = useState("");
  const [savingSocial, setSavingSocial] = useState(false);
  const [connectingPlat, setConnectingPlat] = useState<SocialPlatformKey | null>(null);
  const [copiedUri, setCopiedUri] = useState<string | null>(null);
  const [gdriveStatus, setGdriveStatus] = useState<GDriveStatus | null>(null);
  const [connectingDrive, setConnectingDrive] = useState(false);
  const [offloadingDrive, setOffloadingDrive] = useState(false);

  const clearPoll = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const detachFallback = attachClosedByFallback(dialog);
    const handleClose = () => {
      clearPoll();
      setConnectingPlat(null);
      dialog.returnValue = "";
      onClose();
    };
    dialog.addEventListener("close", handleClose);
    return () => {
      clearPoll();
      detachFallback();
      dialog.removeEventListener("close", handleClose);
    };
  }, [onClose]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      setActiveTab(initialTab);
      setDraftKeys({});
      setSocialDrafts({});
      setIgDirectToken("");
      setRedirectBaseDraft(socialStatus?.redirect_base ?? "");
      fetchGDriveStatus().then(setGdriveStatus).catch(() => {});
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close("");
    }
  }, [open, initialTab, socialStatus?.redirect_base]);

  const handleSaveKeys = async (e: React.FormEvent) => {
    e.preventDefault();
    const payload: Record<string, string> = {};
    for (const [k, v] of Object.entries(draftKeys)) {
      if (v.trim()) payload[k] = v.trim();
    }
    if (Object.keys(payload).length === 0) {
      onNotify("Enter at least one new API key to update.");
      return;
    }
    setSavingKeys(true);
    try {
      const res = await updateApiKeys(payload);
      onStatusUpdated(res.status);
      setDraftKeys({});
      onNotify("API keys saved to backend/.env.", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Could not save API keys.", "error");
    } finally {
      setSavingKeys(false);
    }
  };

  const handleClearCache = async (bucket?: string) => {
    const key = bucket ?? "all";
    setClearingBucket(key);
    try {
      const res = await clearCacheBuckets(bucket ? [bucket] : undefined);
      onStatusUpdated(res.status);
      onNotify(`Cleared ${formatBytes(res.freed_bytes)} of cached files.`, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed to clear cache.", "error");
    } finally {
      setClearingBucket(null);
    }
  };

  const handleRestart = async () => {
    setRestarting(true);
    try {
      await onRestartBackend();
      onNotify("Restarted local ClippedAI engine.", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed to restart engine.", "error");
    } finally {
      setRestarting(false);
    }
  };

  const handleConnectDrive = async () => {
    clearPoll();
    setConnectingDrive(true);
    try {
      const { auth_url } = await startGDriveOAuth();
      await openExternalUrl(auth_url);
      onNotify("Complete Google Drive sign-in in your browser...", "default");
      const started = Date.now();
      pollTimerRef.current = window.setInterval(async () => {
        if (Date.now() - started > 180_000) {
          clearPoll();
          setConnectingDrive(false);
          return;
        }
        try {
          const fresh = await fetchGDriveStatus();
          if (fresh.connected) {
            clearPoll();
            setConnectingDrive(false);
            setGdriveStatus(fresh);
            onNotify(`Connected Google Drive (${fresh.username ?? "ready"})!`, "success");
          }
        } catch {
          // ignore transient poll errors
        }
      }, 1500);
    } catch (err) {
      setConnectingDrive(false);
      onNotify(err instanceof Error ? err.message : "Could not start Google Drive OAuth.", "error");
    }
  };

  const handleDisconnectDrive = async () => {
    try {
      await disconnectGDrive();
      const fresh = await fetchGDriveStatus();
      setGdriveStatus(fresh);
      onNotify("Disconnected Google Drive.", "default");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Could not disconnect Google Drive.", "error");
    }
  };

  const handleToggleDriveSetting = async (field: "auto_upload" | "delete_local", val: boolean) => {
    try {
      const res = await updateGDriveSettings({ [field]: val });
      setGdriveStatus(res.gdrive);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Could not update Google Drive setting.", "error");
    }
  };

  const handleOffloadAllDrive = async () => {
    setOffloadingDrive(true);
    try {
      const res = await offloadAllToGDrive();
      setGdriveStatus(res.gdrive);
      onNotify(
        `Uploaded ${res.uploaded} clip(s) to Google Drive & freed ${formatBytes(res.freed_bytes)} on Mac.`,
        "success"
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed moving clips to Google Drive.", "error");
    } finally {
      setOffloadingDrive(false);
    }
  };

  const handleSavePlatformCreds = async (plat: SocialPlatformKey) => {
    const info = socialStatus?.platforms[plat];
    if (!info) return;
    const payload: Record<string, string> = {};
    const idVal = socialDrafts[info.id_env_key]?.trim();
    const secVal = socialDrafts[info.secret_env_key]?.trim();
    if (idVal) payload[info.id_env_key] = idVal;
    if (secVal) payload[info.secret_env_key] = secVal;
    if (Object.keys(payload).length === 0) {
      onNotify("Enter a Client ID or Secret to save.");
      return;
    }

    setSavingSocial(true);
    try {
      const res = await saveSocialCredentials(payload);
      onSocialUpdated(res.social);
      setSocialDrafts((prev) => {
        const next = { ...prev };
        delete next[info.id_env_key];
        delete next[info.secret_env_key];
        return next;
      });
      onNotify("OAuth app credentials saved.", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Could not save credentials.", "error");
    } finally {
      setSavingSocial(false);
    }
  };

  const handleSaveRedirectBase = async () => {
    setSavingSocial(true);
    try {
      const res = await saveSocialCredentials({
        SOCIAL_REDIRECT_BASE: redirectBaseDraft.trim(),
      });
      onSocialUpdated(res.social);
      onNotify("Redirect base URL updated.", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Could not save redirect base.", "error");
    } finally {
      setSavingSocial(false);
    }
  };

  const handleConnectOAuth = async (plat: SocialPlatformKey) => {
    setConnectingPlat(plat);
    try {
      const { auth_url } = await startSocialOAuth(plat);
      await openExternalUrl(auth_url);

      // Poll until the browser callback stores the OAuth token
      clearPoll();
      let ticks = 0;
      pollTimerRef.current = window.setInterval(async () => {
        ticks += 1;
        try {
          const latest = await fetchSocialStatus();
          onSocialUpdated(latest);
          if (latest.platforms[plat]?.connected) {
            clearPoll();
            setConnectingPlat(null);
            onNotify(
              `Connected ${latest.platforms[plat].username || plat}.`,
              "success"
            );
          } else if (ticks >= 60) {
            clearPoll();
            setConnectingPlat(null);
          }
        } catch {
          // ignore transient poll error
        }
      }, 2000);
    } catch (err) {
      setConnectingPlat(null);
      setExpandedPlatform(plat);
      onNotify(err instanceof Error ? err.message : "Could not start OAuth.", "error");
    }
  };

  const handleConnectIgToken = async () => {
    if (!igDirectToken.trim()) return;
    setSavingSocial(true);
    try {
      const res = await connectInstagramToken(igDirectToken.trim());
      onSocialUpdated(res.social);
      setIgDirectToken("");
      onNotify("Instagram Business Account connected.", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Instagram token failed.", "error");
    } finally {
      setSavingSocial(false);
    }
  };

  const handleDisconnect = async (plat: SocialPlatformKey) => {
    try {
      const res = await disconnectSocialAccount(plat);
      onSocialUpdated(res.social);
      onNotify(`Disconnected ${plat}.`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Disconnect failed.", "error");
    }
  };

  const handleCopyUri = async (plat: string, uri: string) => {
    await copyText(uri);
    setCopiedUri(plat);
    window.setTimeout(() => setCopiedUri((c) => (c === plat ? null : c)), 1500);
  };

  return (
    <dialog
      ref={dialogRef}
      className="native-modal wide"
      aria-labelledby={titleId}
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="modal-header">
        <div style={{ display: "flex", alignItems: "center", gap: "16px", flexWrap: "wrap" }}>
          <h2 id={titleId} className="modal-title">
            Settings
          </h2>
          <div className="segmented-tabs" role="tablist" aria-label="Settings sections">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "engine"}
              className={`segmented-tab${activeTab === "engine" ? " active" : ""}`}
              onClick={() => setActiveTab("engine")}
            >
              Engine & keys
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "social"}
              className={`segmented-tab${activeTab === "social" ? " active" : ""}`}
              onClick={() => setActiveTab("social")}
            >
              Social accounts
            </button>
          </div>
        </div>
        <button
          type="button"
          className="btn btn-ghost btn-icon"
          aria-label="Close settings"
          onClick={() => dialogRef.current?.close("")}
        >
          <X size={16} />
        </button>
      </div>

      <div className="modal-body scroller">
        {activeTab === "engine" ? (
          <>
            {/* Engine Diagnostics */}
            <section style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
              <div className="panel-heading-row">
                <h3 className="panel-heading">Local engine</h3>
                {backendInfo && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleRestart}
                    disabled={restarting}
                  >
                    <RefreshCw size={13} />
                    <span>{restarting ? "Restarting..." : "Restart engine"}</span>
                  </button>
                )}
              </div>

              <div className="diag-grid">
                <div className="diag-item">
                  <span className="diag-label">Accelerator</span>
                  <span className="diag-value">
                    {systemStatus?.accelerator ?? "Unavailable"}
                  </span>
                </div>
                <div className="diag-item">
                  <span className="diag-label">FFmpeg</span>
                  <span className="diag-value">
                    {systemStatus?.ffmpeg.available ? "Installed" : "Missing"}
                  </span>
                </div>
                <div className="diag-item">
                  <span className="diag-label">Python runtime</span>
                  <span className="diag-value">
                    {systemStatus ? `Python ${systemStatus.python_version}` : "Not connected"}
                  </span>
                </div>
                <div className="diag-item">
                  <span className="diag-label">Endpoint</span>
                  <span className="diag-value">
                    {backendInfo?.url ?? "http://127.0.0.1:8000"}
                  </span>
                </div>
              </div>

              {backendInfo?.last_error && (
                <div className="inline-banner error" style={{ margin: 0 }}>
                  <span>{backendInfo.last_error}</span>
                </div>
              )}
            </section>

            {/* Pipeline API Keys */}
            <form
              onSubmit={handleSaveKeys}
              style={{ display: "flex", flexDirection: "column", gap: "12px" }}
            >
              <div className="panel-heading-row">
                <h3 className="panel-heading">Pipeline API keys</h3>
                <button
                  type="submit"
                  className="btn btn-primary btn-sm"
                  disabled={savingKeys || !systemStatus}
                >
                  {savingKeys ? "Saving..." : "Save keys"}
                </button>
              </div>

              {KEY_FIELDS.map((field) => {
                const info = systemStatus?.api_keys?.[field.key];
                return (
                  <div key={field.key} className="key-row">
                    <div className="key-row-head">
                      <label htmlFor={`key-${field.key}`} className="form-label">
                        {field.label}
                      </label>
                      <span
                        className={`key-status ${
                          info?.configured ? "ok" : info?.required ? "missing" : ""
                        }`}
                      >
                        {info?.configured
                          ? `Configured (${info.preview})`
                          : info?.required
                            ? "Required"
                            : "Optional"}
                      </span>
                    </div>
                    <input
                      id={`key-${field.key}`}
                      type="password"
                      className="text-input mono"
                      autoComplete="off"
                      placeholder={
                        info?.configured
                          ? "Leave blank to keep existing key"
                          : "Paste API key"
                      }
                      value={draftKeys[field.key] ?? ""}
                      onChange={(e) =>
                        setDraftKeys((prev) => ({
                          ...prev,
                          [field.key]: e.target.value,
                        }))
                      }
                    />
                    <span className="form-hint">{field.hint}</span>
                  </div>
                );
              })}
            </form>

            {/* Google Drive Cloud Storage */}
            <section className="social-card" style={{ marginTop: "4px" }}>
              <div className="social-card-head">
                <div>
                  <div style={{ display: "flex", alignItems: "center", gap: "8px", fontWeight: 600 }}>
                    <Cloud size={15} />
                    <span>Google Drive Storage</span>
                    <span
                      className={`key-status ${gdriveStatus?.connected ? "ok" : ""}`}
                      style={{ marginLeft: "4px" }}
                    >
                      {gdriveStatus?.connected
                        ? `Connected (${gdriveStatus.username ?? "ready"})`
                        : "Not connected"}
                    </span>
                  </div>
                  <div className="form-hint" style={{ marginTop: "3px" }}>
                    Automatically save rendered clips to Google Drive (<code>{gdriveStatus?.root_folder ?? "ClippedAI"}/</code>) and delete heavy local files from your Mac.
                  </div>
                </div>
                <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
                  {gdriveStatus?.connected ? (
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={handleDisconnectDrive}
                    >
                      <Unlink size={13} />
                      <span>Disconnect</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={handleConnectDrive}
                      disabled={connectingDrive || !gdriveStatus?.app_configured}
                    >
                      <Link2 size={13} />
                      <span>{connectingDrive ? "Waiting for browser..." : "Connect Google Drive"}</span>
                    </button>
                  )}
                </div>
              </div>
              {gdriveStatus?.connected && (
                <div className="social-card-body" style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
                  <label style={{ display: "flex", alignItems: "center", gap: "8px", cursor: "pointer", fontSize: "13px" }}>
                    <input
                      type="checkbox"
                      checked={gdriveStatus.auto_upload}
                      onChange={(e) => handleToggleDriveSetting("auto_upload", e.target.checked)}
                    />
                    <span>Auto-upload finished clips to Google Drive</span>
                  </label>
                  <label style={{ display: "flex", alignItems: "center", gap: "8px", cursor: "pointer", fontSize: "13px" }}>
                    <input
                      type="checkbox"
                      checked={gdriveStatus.delete_local}
                      onChange={(e) => handleToggleDriveSetting("delete_local", e.target.checked)}
                    />
                    <span>Delete local video & scratch files after upload (keep Mac disk free)</span>
                  </label>
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", paddingTop: "4px" }}>
                    <span className="form-hint">
                      Local clips on Mac: {formatBytes(gdriveStatus.local_clips_bytes)}
                    </span>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={handleOffloadAllDrive}
                      disabled={offloadingDrive || gdriveStatus.local_clips_bytes === 0}
                    >
                      <Cloud size={13} />
                      <span>{offloadingDrive ? "Moving to Drive..." : "Move existing clips to Drive"}</span>
                    </button>
                  </div>
                </div>
              )}
            </section>

            {/* Cache Management */}
            {systemStatus && (
              <section style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
                <div className="panel-heading-row">
                  <h3 className="panel-heading">
                    Pipeline cache ({formatBytes(systemStatus.total_cache_bytes)})
                  </h3>
                  <button
                    type="button"
                    className="btn btn-danger-soft btn-sm"
                    onClick={() => handleClearCache()}
                    disabled={
                      clearingBucket !== null || systemStatus.total_cache_bytes === 0
                    }
                  >
                    <Trash2 size={13} />
                    <span>Clear all cache</span>
                  </button>
                </div>

                <div className="cache-list">
                  {Object.entries(systemStatus.caches).map(([bucket, info]) => (
                    <div key={bucket} className="cache-row">
                      <div>
                        <div style={{ fontWeight: 500 }}>
                          {CACHE_LABELS[bucket] ?? bucket}
                        </div>
                        <div className="form-hint">{formatBytes(info.size_bytes)}</div>
                      </div>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        disabled={clearingBucket !== null || info.size_bytes === 0}
                        onClick={() => handleClearCache(bucket)}
                      >
                        {clearingBucket === bucket ? "Clearing..." : "Clear"}
                      </button>
                    </div>
                  ))}
                </div>
              </section>
            )}
          </>
        ) : (
          /* Social Accounts Tab */
          <div style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
            <p className="rationale-text">
              Connect your official YouTube, Instagram Business, X, and TikTok accounts so
              ClippedAI can upload rendered clips directly and copy all live post URLs for
              Content Rewards.
            </p>

            {SOCIAL_PLATFORMS.map((plat) => {
              const info = socialStatus?.platforms[plat.key];
              const isExpanded = expandedPlatform === plat.key;
              const isConnected = Boolean(info?.connected);

              return (
                <div key={plat.key} className="social-card">
                  <div className="social-card-head">
                    <div>
                      <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                        <strong style={{ fontSize: "14px", fontWeight: 600 }}>
                          {plat.name}
                        </strong>
                        <span
                          className={`key-status ${isConnected ? "ok" : ""}`}
                        >
                          {isConnected
                            ? `Connected (${info?.username || "Active"})`
                            : info?.app_configured
                              ? "App ready"
                              : "Setup required"}
                        </span>
                      </div>
                      <div className="form-hint" style={{ marginTop: "2px" }}>
                        {isConnected && info?.account_id
                          ? `Account ID: ${info.account_id}`
                          : plat.note}
                      </div>
                    </div>

                    <div style={{ display: "flex", alignItems: "center", gap: "6px", flexShrink: 0 }}>
                      {isConnected ? (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => void handleDisconnect(plat.key)}
                        >
                          <Unlink size={13} />
                          <span>Disconnect</span>
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          disabled={connectingPlat === plat.key}
                          onClick={() => void handleConnectOAuth(plat.key)}
                        >
                          <Link2 size={13} />
                          <span>
                            {connectingPlat === plat.key ? "Waiting for browser..." : "Connect"}
                          </span>
                        </button>
                      )}

                      <button
                        type="button"
                        className="btn btn-ghost btn-icon"
                        aria-label={`Configure ${plat.name} credentials`}
                        onClick={() =>
                          setExpandedPlatform(isExpanded ? null : plat.key)
                        }
                      >
                        {isExpanded ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
                      </button>
                    </div>
                  </div>

                  {isExpanded && info && (
                    <div className="social-card-body">
                      <div className="copy-block">
                        <div className="copy-block-header">
                          <span className="copy-block-label">OAuth Redirect URI</span>
                          <div style={{ display: "flex", gap: "6px" }}>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={() => void openExternalUrl(plat.portalUrl)}
                            >
                              <ExternalLink size={12} />
                              <span>{plat.portalName}</span>
                            </button>
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => void handleCopyUri(plat.key, info.redirect_uri)}
                            >
                              {copiedUri === plat.key ? <Check size={12} /> : <Copy size={12} />}
                              <span>Copy URI</span>
                            </button>
                          </div>
                        </div>
                        <div className="copy-box" style={{ fontFamily: "var(--font-mono)", fontSize: "11.5px" }}>
                          {info.redirect_uri}
                        </div>
                      </div>

                      <div className="diag-grid">
                        <div className="form-field">
                          <label className="form-label" htmlFor={`cred-${info.id_env_key}`}>
                            {plat.idLabel}
                          </label>
                          <input
                            id={`cred-${info.id_env_key}`}
                            type="text"
                            className="text-input mono"
                            placeholder={
                              info.client_id_preview
                                ? `Saved (${info.client_id_preview})`
                                : "Paste Client ID"
                            }
                            value={socialDrafts[info.id_env_key] ?? ""}
                            onChange={(e) =>
                              setSocialDrafts((prev) => ({
                                ...prev,
                                [info.id_env_key]: e.target.value,
                              }))
                            }
                          />
                        </div>

                        <div className="form-field">
                          <label className="form-label" htmlFor={`cred-${info.secret_env_key}`}>
                            {plat.secretLabel}
                          </label>
                          <input
                            id={`cred-${info.secret_env_key}`}
                            type="password"
                            className="text-input mono"
                            placeholder={
                              info.client_secret_configured
                                ? "Saved (leave blank to keep)"
                                : "Paste Client Secret"
                            }
                            value={socialDrafts[info.secret_env_key] ?? ""}
                            onChange={(e) =>
                              setSocialDrafts((prev) => ({
                                ...prev,
                                [info.secret_env_key]: e.target.value,
                              }))
                            }
                          />
                        </div>
                      </div>

                      <div style={{ display: "flex", justifyContent: "flex-end" }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          disabled={savingSocial}
                          onClick={() => void handleSavePlatformCreds(plat.key)}
                        >
                          Save {plat.name} credentials
                        </button>
                      </div>

                      {plat.key === "instagram" && (
                        <div
                          style={{
                            paddingTop: "10px",
                            borderTop: "1px solid var(--hairline)",
                            display: "flex",
                            flexDirection: "column",
                            gap: "8px",
                          }}
                        >
                          <span className="form-label">
                            Quick Dev Mode connect (paste Meta Graph API User Token)
                          </span>
                          <div style={{ display: "flex", gap: "8px" }}>
                            <input
                              type="password"
                              className="text-input mono"
                              placeholder="EAA..."
                              value={igDirectToken}
                              onChange={(e) => setIgDirectToken(e.target.value)}
                            />
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              disabled={savingSocial || !igDirectToken.trim()}
                              onClick={() => void handleConnectIgToken()}
                            >
                              Connect token
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}

            {/* Optional HTTPS Redirect Base for Meta / TikTok */}
            <div className="social-card">
              <div className="form-field">
                <label className="form-label" htmlFor="social-redirect-base">
                  Custom HTTPS Redirect Base URL (optional, for TikTok / Meta OAuth)
                </label>
                <div style={{ display: "flex", gap: "8px" }}>
                  <input
                    id="social-redirect-base"
                    type="url"
                    className="text-input mono"
                    placeholder="http://127.0.0.1:8000 (or https://your-tunnel.trycloudflare.com)"
                    value={redirectBaseDraft}
                    onChange={(e) => setRedirectBaseDraft(e.target.value)}
                  />
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={savingSocial}
                    onClick={() => void handleSaveRedirectBase()}
                  >
                    Save
                  </button>
                </div>
                <span className="form-hint">
                  Google and X accept localhost redirect URIs directly. For TikTok or Meta
                  OAuth redirects, point a local HTTPS tunnel to port 8000 and set its base URL here.
                </span>
              </div>
            </div>
          </div>
        )}
      </div>

      <form method="dialog" className="modal-footer">
        <button type="submit" value="close" className="btn btn-secondary">
          Done
        </button>
      </form>
    </dialog>
  );
}
