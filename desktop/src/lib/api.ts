import type {
  CampaignBrowserStatus,
  CampaignPreset,
  GDriveStatus,
  JobItem,
  LibraryProject,
  LiveDiscoverResponse,
  LiveSessionCreatePayload,
  LiveWatchSession,
  PublicationRecord,
  SocialPlatformKey,
  SocialStatusResponse,
  SystemStatus,
} from "../types";
import { isTauriRuntime } from "./desktop";

let apiBaseUrl = isTauriRuntime() ? "http://127.0.0.1:8000" : "";

export function setApiBaseUrl(url: string): void {
  apiBaseUrl = url.replace(/\/+$/, "");
}

export function getApiBaseUrl(): string {
  return apiBaseUrl;
}

export function resolveMediaUrl(relativeOrAbsolute?: string | null): string {
  if (!relativeOrAbsolute) return "";
  if (/^https?:\/\//i.test(relativeOrAbsolute)) return relativeOrAbsolute;
  const normalized = relativeOrAbsolute.startsWith("/")
    ? relativeOrAbsolute
    : `/${relativeOrAbsolute}`;
  return `${apiBaseUrl}${normalized}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${apiBaseUrl}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export async function fetchHealth(): Promise<{ status: string; service: string }> {
  return requestJson("/health");
}

export async function fetchSystemStatus(): Promise<SystemStatus> {
  return requestJson("/api/system/status");
}

export async function updateApiKeys(
  keys: Record<string, string>
): Promise<{ ok: boolean; updated: string[]; status: SystemStatus }> {
  return requestJson("/api/system/keys", {
    method: "POST",
    body: JSON.stringify(keys),
  });
}

export async function clearCacheBuckets(
  buckets?: string[]
): Promise<{ ok: boolean; cleared: string[]; freed_bytes: number; status: SystemStatus }> {
  return requestJson("/api/system/cache/clear", {
    method: "POST",
    body: JSON.stringify({ buckets: buckets ?? null }),
  });
}

export async function fetchLibrary(): Promise<{
  clips_dir: string;
  count: number;
  projects: LibraryProject[];
}> {
  return requestJson("/api/library");
}

export async function deleteProject(slug: string): Promise<{ ok: boolean; deleted: string }> {
  return requestJson(`/api/library/${encodeURIComponent(slug)}`, {
    method: "DELETE",
  });
}

export interface CreateJobPayload {
  youtube_url?: string;
  local_file_path?: string;
  aspect_ratio: "9:16" | "gaming_split" | "original";
  clip_video: boolean;
  num_clips?: number;
  burn_subtitles: boolean;
  user_focus?: string;
  campaign_id?: string;
  visual_rule_check?: boolean;
  auto_publish?: boolean;
  auto_publish_platforms?: string[];
  auto_publish_min_score?: number;
  auto_publish_privacy?: "public" | "unlisted" | "private";
}

export async function createJob(
  payload: CreateJobPayload
): Promise<{ task_id: string; status: string; progress_url: string; task_url: string }> {
  return requestJson("/api/jobs", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function uploadVideoJob(
  file: File,
  options: Omit<CreateJobPayload, "youtube_url" | "local_file_path">
): Promise<{ task_id: string; status: string; progress_url: string; task_url: string }> {
  const form = new FormData();
  form.append("file", file);
  form.append("aspect_ratio", options.aspect_ratio);
  form.append("clip_video", String(options.clip_video));
  if (options.num_clips) {
    form.append("num_clips", String(options.num_clips));
  }
  form.append("burn_subtitles", String(options.burn_subtitles));
  if (options.user_focus) {
    form.append("user_focus", options.user_focus);
  }
  if (options.campaign_id) {
    form.append("campaign_id", options.campaign_id);
  }
  if (options.visual_rule_check !== undefined) {
    form.append("visual_rule_check", String(options.visual_rule_check));
  }
  return requestJson("/api/process", {
    method: "POST",
    body: form,
  });
}

export async function fetchJobs(): Promise<{ jobs: JobItem[] }> {
  return requestJson("/api/jobs");
}

export async function fetchTask(taskId: string): Promise<JobItem> {
  return requestJson(`/api/tasks/${encodeURIComponent(taskId)}`);
}

export function subscribeTaskProgress(
  taskId: string,
  onEvent: (event: {
    stage: string;
    message: string;
    percent: number;
    project_slug?: string;
  }) => void,
  onDone?: () => void
): () => void {
  const url = `${apiBaseUrl}/api/progress/${encodeURIComponent(taskId)}`;
  const source = new EventSource(url);

  source.onmessage = (msg) => {
    try {
      const data = JSON.parse(msg.data);
      onEvent(data);
      if (data.stage === "completed" || data.stage === "error") {
        source.close();
        onDone?.();
      }
    } catch {
      // ignore malformed heartbeat
    }
  };

  source.onerror = () => {
    source.close();
    onDone?.();
  };

  return () => {
    source.close();
  };
}

export async function fetchSocialStatus(): Promise<SocialStatusResponse> {
  return requestJson("/api/social/status");
}

export async function saveSocialCredentials(
  payload: Record<string, string>
): Promise<{ ok: boolean; updated: string[]; social: SocialStatusResponse }> {
  return requestJson("/api/social/credentials", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function startSocialOAuth(
  platform: SocialPlatformKey
): Promise<{ auth_url: string; redirect_uri: string; state: string }> {
  return requestJson(`/api/social/auth/${platform}/start`, {
    method: "POST",
  });
}

export async function connectInstagramToken(
  accessToken: string
): Promise<{ ok: boolean; social: SocialStatusResponse }> {
  return requestJson("/api/social/auth/instagram/token", {
    method: "POST",
    body: JSON.stringify({ access_token: accessToken }),
  });
}

export async function disconnectSocialAccount(
  platform: SocialPlatformKey
): Promise<{ ok: boolean; social: SocialStatusResponse }> {
  return requestJson(`/api/social/accounts/${platform}`, {
    method: "DELETE",
  });
}

export async function fetchGDriveStatus(): Promise<GDriveStatus> {
  return requestJson("/api/gdrive/status");
}

export async function updateGDriveSettings(payload: {
  auto_upload?: boolean;
  delete_local?: boolean;
  root_folder?: string;
}): Promise<{ ok: boolean; gdrive: GDriveStatus }> {
  return requestJson("/api/gdrive/settings", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function offloadAllToGDrive(): Promise<{
  ok: boolean;
  uploaded: number;
  freed_bytes: number;
  gdrive: GDriveStatus;
}> {
  return requestJson("/api/gdrive/offload-all", {
    method: "POST",
  });
}

export async function startGDriveOAuth(): Promise<{
  auth_url: string;
  redirect_uri: string;
  state: string;
}> {
  return requestJson("/api/social/auth/gdrive/start", {
    method: "POST",
  });
}

export async function disconnectGDrive(): Promise<{ ok: boolean }> {
  return requestJson("/api/social/accounts/gdrive", {
    method: "DELETE",
  });
}

export async function fetchProjectPublications(
  slug: string
): Promise<{ slug: string; publications: Record<string, PublicationRecord[]> }> {
  return requestJson(`/api/social/publications/${encodeURIComponent(slug)}`);
}

export interface PublishPlatformPayload {
  title?: string;
  caption?: string;
  description?: string;
  tags?: string[];
  privacy_status?: "public" | "unlisted" | "private";
  tiktok_mode?: "inbox" | "direct";
  tiktok_privacy?: "PUBLIC_TO_EVERYONE" | "SELF_ONLY";
}

export async function publishClipToSocials(payload: {
  project_slug: string;
  clip_index: number;
  platforms: SocialPlatformKey[];
  options: Partial<Record<SocialPlatformKey, PublishPlatformPayload>>;
}): Promise<{
  ok: boolean;
  results: PublicationRecord[];
  publications: PublicationRecord[];
}> {
  return requestJson("/api/social/publish", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function discoverLiveStreams(params: {
  query: string;
  platform?: "all" | "twitch" | "youtube";
  language?: "all" | "en";
  min_viewers?: number;
  limit?: number;
  refresh?: boolean;
}): Promise<LiveDiscoverResponse> {
  const qs = new URLSearchParams();
  qs.set("query", params.query);
  if (params.platform) qs.set("platform", params.platform);
  if (params.language) qs.set("language", params.language);
  if (params.min_viewers !== undefined) qs.set("min_viewers", String(params.min_viewers));
  if (params.limit !== undefined) qs.set("limit", String(params.limit));
  if (params.refresh) qs.set("refresh", "true");
  return requestJson(`/api/live/discover?${qs.toString()}`);
}

export async function fetchLiveSessions(): Promise<{ sessions: LiveWatchSession[] }> {
  return requestJson("/api/live/sessions");
}

export async function startLiveSession(
  payload: LiveSessionCreatePayload
): Promise<{ session: LiveWatchSession }> {
  return requestJson("/api/live/sessions", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function stopLiveSession(
  sessionId: string
): Promise<{ session: LiveWatchSession }> {
  return requestJson(`/api/live/sessions/${encodeURIComponent(sessionId)}/stop`, {
    method: "POST",
  });
}

export async function triggerManualLiveClip(
  sessionId: string
): Promise<{ session: LiveWatchSession }> {
  return requestJson(`/api/live/sessions/${encodeURIComponent(sessionId)}/clip-now`, {
    method: "POST",
  });
}

export async function resetLiveFacecam(
  sessionId: string
): Promise<{ session: LiveWatchSession }> {
  return requestJson(`/api/live/sessions/${encodeURIComponent(sessionId)}/reset-facecam`, {
    method: "POST",
  });
}

export async function deleteLiveSession(
  sessionId: string
): Promise<{ ok: boolean }> {
  return requestJson(`/api/live/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
}

export async function fetchCampaigns(): Promise<{ campaigns: CampaignPreset[] }> {
  return requestJson("/api/campaigns");
}

export async function deleteCampaign(campaignId: string): Promise<{ ok: boolean }> {
  return requestJson(`/api/campaigns/${encodeURIComponent(campaignId)}`, {
    method: "DELETE",
  });
}

export async function fetchCampaignBrowserStatus(): Promise<CampaignBrowserStatus> {
  return requestJson("/api/campaigns/browser/status");
}

export async function openCampaignBrowser(
  url?: string
): Promise<CampaignBrowserStatus> {
  return requestJson("/api/campaigns/browser/open", {
    method: "POST",
    body: JSON.stringify(url ? { url } : {}),
  });
}

export async function importCampaignFromBrowser(
  tabId?: string
): Promise<{ campaign: CampaignPreset }> {
  return requestJson("/api/campaigns/import-from-browser", {
    method: "POST",
    body: JSON.stringify(tabId ? { tab_id: tabId } : {}),
  });
}
