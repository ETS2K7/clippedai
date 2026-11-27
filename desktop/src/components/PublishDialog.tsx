import { useEffect, useId, useMemo, useRef, useState } from "react";
import {
  Check,
  CheckCircle2,
  Copy,
  ExternalLink,
  Loader2,
  Send,
  Settings,
  X,
  XCircle,
} from "lucide-react";
import type {
  ClipItem,
  PublicationRecord,
  SocialPlatformKey,
  SocialStatusResponse,
} from "../types";
import { publishClipToSocials, type PublishPlatformPayload } from "../lib/api";
import { attachClosedByFallback } from "../lib/dialog";
import { copyText, openExternalUrl } from "../lib/desktop";

interface PublishDialogProps {
  open: boolean;
  projectSlug: string;
  clip: ClipItem;
  socialStatus: SocialStatusResponse | null;
  onClose: () => void;
  onPublished: (clipIndex: number, updated: PublicationRecord[]) => void;
  onOpenSocialSettings: () => void;
  onNotify: (text: string, tone?: "default" | "success" | "error") => void;
}

const PLATFORM_META: Array<{ key: SocialPlatformKey; label: string; short: string }> = [
  { key: "youtube", label: "YouTube Shorts", short: "YouTube" },
  { key: "instagram", label: "Instagram Reels", short: "Instagram" },
  { key: "x", label: "X (Twitter)", short: "X" },
  { key: "tiktok", label: "TikTok", short: "TikTok" },
];

export function PublishDialog({
  open,
  projectSlug,
  clip,
  socialStatus,
  onClose,
  onPublished,
  onOpenSocialSettings,
  onNotify,
}: PublishDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();

  const [selected, setSelected] = useState<Record<SocialPlatformKey, boolean>>({
    youtube: false,
    instagram: false,
    x: false,
    tiktok: false,
  });

  const [ytTitle, setYtTitle] = useState("");
  const [ytDesc, setYtDesc] = useState("");
  const [ytPrivacy, setYtPrivacy] = useState<"public" | "unlisted" | "private">("public");
  const [igCaption, setIgCaption] = useState("");
  const [xCaption, setXCaption] = useState("");
  const [ttCaption, setTtCaption] = useState("");
  const [ttMode, setTtMode] = useState<"inbox" | "direct">("inbox");

  const [publishing, setPublishing] = useState(false);
  const [results, setResults] = useState<PublicationRecord[] | null>(null);
  const [copiedAll, setCopiedAll] = useState(false);

  // Sync prefilled copy from clip's SEO pack whenever modal opens
  useEffect(() => {
    if (!open) return;
    const seo = clip.seo_pack ?? {};
    const yt = seo.youtube_shorts;
    const ig = seo.instagram_reels;
    const tt = seo.tiktok;

    setYtTitle((yt?.title_options?.[0] || clip.title || `Clip ${clip.index}`).slice(0, 98));
    setYtDesc(yt?.description || `${clip.title}\n\n#Shorts`);
    setIgCaption(ig?.caption || `${clip.title}\n\n#reels`);
    setXCaption((tt?.caption || clip.title).slice(0, 280));
    setTtCaption(tt?.caption || `${clip.title} #fyp #viral`);
    setResults(null);
    setCopiedAll(false);

    const nextSelected: Record<SocialPlatformKey, boolean> = {
      youtube: Boolean(socialStatus?.platforms.youtube?.connected),
      instagram: Boolean(socialStatus?.platforms.instagram?.connected),
      x: Boolean(socialStatus?.platforms.x?.connected),
      tiktok: Boolean(socialStatus?.platforms.tiktok?.connected),
    };
    setSelected(nextSelected);
  }, [open, clip, socialStatus]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const detachFallback = attachClosedByFallback(dialog);
    const handleClose = () => {
      dialog.returnValue = "";
      onClose();
    };
    dialog.addEventListener("close", handleClose);
    return () => {
      detachFallback();
      dialog.removeEventListener("close", handleClose);
    };
  }, [onClose]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close("");
    }
  }, [open]);

  const activePlatforms = useMemo(
    () =>
      PLATFORM_META.map((p) => p.key).filter(
        (key) => selected[key] && socialStatus?.platforms[key]?.connected
      ),
    [selected, socialStatus]
  );

  const anyConnected = useMemo(
    () =>
      PLATFORM_META.some((p) => Boolean(socialStatus?.platforms[p.key]?.connected)),
    [socialStatus]
  );

  const liveUrls = useMemo(
    () => (results ?? []).map((r) => r.url).filter((u): u is string => Boolean(u)),
    [results]
  );

  const handlePublish = async (e: React.FormEvent) => {
    e.preventDefault();
    if (activePlatforms.length === 0) return;

    setPublishing(true);
    setResults(null);

    const options: Partial<Record<SocialPlatformKey, PublishPlatformPayload>> = {};
    if (selected.youtube) {
      options.youtube = {
        title: ytTitle,
        description: ytDesc,
        tags: clip.seo_pack?.youtube_shorts?.tags,
        privacy_status: ytPrivacy,
      };
    }
    if (selected.instagram) {
      options.instagram = { caption: igCaption };
    }
    if (selected.x) {
      options.x = { caption: xCaption };
    }
    if (selected.tiktok) {
      options.tiktok = {
        caption: ttCaption,
        tiktok_mode: ttMode,
        tiktok_privacy: ttMode === "direct" ? "PUBLIC_TO_EVERYONE" : "SELF_ONLY",
      };
    }

    try {
      const resp = await publishClipToSocials({
        project_slug: projectSlug,
        clip_index: clip.index,
        platforms: activePlatforms,
        options,
      });
      setResults(resp.results);
      onPublished(clip.index, resp.publications);
      const okCount = resp.results.filter((r) => r.status !== "failed").length;
      if (okCount > 0) {
        onNotify(`Published to ${okCount} platform${okCount === 1 ? "" : "s"}.`, "success");
      } else {
        onNotify("Publishing failed. See error details below.", "error");
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Publishing failed.", "error");
    } finally {
      setPublishing(false);
    }
  };

  const handleCopyAllUrls = async () => {
    if (liveUrls.length === 0) return;
    await copyText(liveUrls.join("\n"));
    setCopiedAll(true);
    window.setTimeout(() => setCopiedAll(false), 1800);
  };

  return (
    <dialog
      ref={dialogRef}
      className="native-modal wide"
      aria-labelledby={titleId}
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="modal-header">
        <div>
          <h2 id={titleId} className="modal-title">
            Publish Clip {clip.index}
          </h2>
          <div className="form-hint" style={{ marginTop: "2px" }}>
            {clip.title}
          </div>
        </div>
        <button
          type="button"
          className="btn btn-ghost btn-icon"
          aria-label="Close publish dialog"
          onClick={() => dialogRef.current?.close("")}
        >
          <X size={16} />
        </button>
      </div>

      <form onSubmit={handlePublish} style={{ display: "contents" }}>
        <div className="modal-body scroller">
          {!anyConnected && (
            <div className="inline-banner warning" style={{ margin: 0 }}>
              <span>
                No social accounts are connected yet. Connect YouTube, Instagram, X, or TikTok
                in Settings to publish directly from ClippedAI.
              </span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => {
                  dialogRef.current?.close("");
                  onOpenSocialSettings();
                }}
              >
                <Settings size={13} />
                <span>Connect accounts</span>
              </button>
            </div>
          )}

          {/* Platform selector pills */}
          <section style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
            <div className="panel-heading-row">
              <h3 className="panel-heading">Destinations</h3>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => {
                  dialogRef.current?.close("");
                  onOpenSocialSettings();
                }}
              >
                <Settings size={13} />
                <span>Manage accounts</span>
              </button>
            </div>

            <div className="platform-toggle-grid">
              {PLATFORM_META.map((plat) => {
                const info = socialStatus?.platforms[plat.key];
                const isConnected = Boolean(info?.connected);
                const isChecked = isConnected && selected[plat.key];
                return (
                  <button
                    key={plat.key}
                    type="button"
                    disabled={!isConnected || publishing}
                    className={`platform-toggle-card${isChecked ? " active" : ""}`}
                    onClick={() =>
                      setSelected((prev) => ({ ...prev, [plat.key]: !prev[plat.key] }))
                    }
                  >
                    <div className="platform-toggle-top">
                      <span className="platform-toggle-name">{plat.label}</span>
                      <span
                        className={`status-dot ${isConnected ? "ready" : ""}`}
                        aria-hidden="true"
                      />
                    </div>
                    <span className="platform-toggle-handle">
                      {isConnected ? info?.username || "Connected" : "Not connected"}
                    </span>
                  </button>
                );
              })}
            </div>
          </section>

          {/* Per-platform editable copy */}
          {selected.youtube && socialStatus?.platforms.youtube?.connected && (
            <section className="publish-section">
              <div className="panel-heading-row">
                <h3 className="panel-heading">YouTube Shorts</h3>
                <div className="choice-pills" style={{ width: "auto" }}>
                  {(["public", "unlisted", "private"] as const).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      className={`choice-pill${ytPrivacy === mode ? " active" : ""}`}
                      style={{ padding: "5px 10px", fontSize: "11.5px" }}
                      onClick={() => setYtPrivacy(mode)}
                    >
                      {mode[0].toUpperCase() + mode.slice(1)}
                    </button>
                  ))}
                </div>
              </div>
              <input
                type="text"
                className="text-input"
                maxLength={100}
                value={ytTitle}
                onChange={(e) => setYtTitle(e.target.value)}
                placeholder="YouTube Shorts title"
                aria-label="YouTube Shorts title"
              />
              <textarea
                className="text-input text-area"
                rows={3}
                value={ytDesc}
                onChange={(e) => setYtDesc(e.target.value)}
                placeholder="Description and hashtags"
                aria-label="YouTube Shorts description"
              />
            </section>
          )}

          {selected.instagram && socialStatus?.platforms.instagram?.connected && (
            <section className="publish-section">
              <h3 className="panel-heading">Instagram Reels</h3>
              <textarea
                className="text-input text-area"
                rows={3}
                value={igCaption}
                onChange={(e) => setIgCaption(e.target.value)}
                placeholder="Instagram Reels caption"
                aria-label="Instagram Reels caption"
              />
            </section>
          )}

          {selected.x && socialStatus?.platforms.x?.connected && (
            <section className="publish-section">
              <div className="panel-heading-row">
                <h3 className="panel-heading">X (Twitter)</h3>
                <span className="form-hint" style={{ fontVariantNumeric: "tabular-nums" }}>
                  {xCaption.length}/280
                </span>
              </div>
              <textarea
                className="text-input text-area"
                rows={2}
                maxLength={280}
                value={xCaption}
                onChange={(e) => setXCaption(e.target.value)}
                placeholder="Post text"
                aria-label="X post text"
              />
            </section>
          )}

          {selected.tiktok && socialStatus?.platforms.tiktok?.connected && (
            <section className="publish-section">
              <div className="panel-heading-row">
                <h3 className="panel-heading">TikTok</h3>
                <div className="choice-pills" style={{ width: "auto" }}>
                  <button
                    type="button"
                    className={`choice-pill${ttMode === "inbox" ? " active" : ""}`}
                    style={{ padding: "5px 10px", fontSize: "11.5px" }}
                    onClick={() => setTtMode("inbox")}
                  >
                    Inbox draft
                  </button>
                  <button
                    type="button"
                    className={`choice-pill${ttMode === "direct" ? " active" : ""}`}
                    style={{ padding: "5px 10px", fontSize: "11.5px" }}
                    onClick={() => setTtMode("direct")}
                  >
                    Direct post
                  </button>
                </div>
              </div>
              <textarea
                className="text-input text-area"
                rows={2}
                value={ttCaption}
                onChange={(e) => setTtCaption(e.target.value)}
                placeholder="TikTok caption"
                aria-label="TikTok caption"
              />
              <span className="form-hint">
                {ttMode === "inbox"
                  ? "Sends the clip to your TikTok mobile app drafts so you can attach trending audio and tap Post (works without TikTok audit)."
                  : "Publishes directly via TikTok Direct Post (requires TikTok developer audit for public visibility)."}
              </span>
            </section>
          )}

          {/* Publish Results */}
          {results && results.length > 0 && (
            <section className="publish-section">
              <div className="panel-heading-row">
                <h3 className="panel-heading">Publish results</h3>
                {liveUrls.length > 0 && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={handleCopyAllUrls}
                  >
                    {copiedAll ? <Check size={13} /> : <Copy size={13} />}
                    <span>
                      {copiedAll
                        ? "Copied for Content Rewards"
                        : `Copy ${liveUrls.length} live URL${liveUrls.length === 1 ? "" : "s"}`}
                    </span>
                  </button>
                )}
              </div>

              <div className="pub-results-list">
                {results.map((r, idx) => (
                  <div key={`${r.platform}-${idx}`} className="pub-result-row">
                    <div style={{ display: "flex", alignItems: "center", gap: "8px", minWidth: 0 }}>
                      {r.status === "failed" ? (
                        <XCircle size={15} color="var(--danger)" />
                      ) : (
                        <CheckCircle2 size={15} color="var(--success)" />
                      )}
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 600, fontSize: "13px" }}>
                          {PLATFORM_META.find((p) => p.key === r.platform)?.label ?? r.platform}
                          {r.status === "draft_sent" ? " (Sent to TikTok Inbox)" : ""}
                        </div>
                        {r.url && (
                          <div className="form-hint" style={{ wordBreak: "break-all" }}>
                            {r.url}
                          </div>
                        )}
                        {r.error && (
                          <div style={{ fontSize: "12px", color: "var(--danger)" }}>
                            {r.error}
                          </div>
                        )}
                      </div>
                    </div>

                    {r.url && (
                      <button
                        type="button"
                        className="btn btn-ghost btn-icon"
                        aria-label={`Open ${r.platform} post`}
                        onClick={() => void openExternalUrl(r.url!)}
                      >
                        <ExternalLink size={14} />
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>

        <div className="modal-footer">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => dialogRef.current?.close("")}
            disabled={publishing}
          >
            Close
          </button>
          <button
            type="submit"
            className="btn btn-primary"
            disabled={publishing || activePlatforms.length === 0}
          >
            {publishing ? <Loader2 size={14} /> : <Send size={14} />}
            <span>
              {publishing
                ? "Uploading clip..."
                : `Publish to ${activePlatforms.length} platform${activePlatforms.length === 1 ? "" : "s"}`}
            </span>
          </button>
        </div>
      </form>
    </dialog>
  );
}
