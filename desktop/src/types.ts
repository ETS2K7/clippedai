export interface YouTubeShortsSEO {
  title_options?: string[];
  description?: string;
  tags?: string[];
}

export interface TikTokSEO {
  caption?: string;
  recommended_sound?: string;
  hashtags?: string[];
}

export interface InstagramReelsSEO {
  caption?: string;
  call_to_action?: string;
  hashtags?: string[];
}

export interface SEOPack {
  youtube_shorts?: YouTubeShortsSEO;
  tiktok?: TikTokSEO;
  instagram_reels?: InstagramReelsSEO;
}

export interface ClipItem {
  id: string;
  index: number;
  title: string;
  start_time?: number | null;
  end_time?: number | null;
  duration: number;
  virality_score: number;
  hook_type: string;
  hook_rationale: string;
  video_url: string;
  video_path?: string | null;
  drive_file_id?: string | null;
  drive_url?: string | null;
  stored_in_drive?: boolean;
  thumbnail_url?: string | null;
  thumbnail_path?: string | null;
  ass_url?: string | null;
  srt_url?: string | null;
  file_size_bytes?: number;
  seo_pack?: SEOPack;
}

export interface LibraryProject {
  slug: string;
  title: string;
  project_dir: string;
  assets_dir: string;
  aspect_ratio: string;
  clip_count: number;
  top_virality_score: number;
  total_size_bytes: number;
  created_at: string;
  updated_ts: number;
  cover_thumbnail_url?: string | null;
  seo_summary_url?: string | null;
  clips: ClipItem[];
}

export interface JobLogEntry {
  timestamp: string;
  stage: string;
  message: string;
  percent: number;
}

export interface JobItem {
  task_id: string;
  status: "queued" | "processing" | "completed" | "failed";
  stage: string;
  message: string;
  percent: number;
  source_label: string;
  source_kind: "youtube" | "local" | "upload";
  aspect_ratio: string;
  clip_video: boolean;
  num_clips?: number;
  burn_subtitles: boolean;
  user_focus?: string | null;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  project_slug?: string | null;
  logs: JobLogEntry[];
  error?: string | null;
  result?: {
    source_title?: string;
    elapsed_seconds?: number;
    project_slug?: string;
    clips?: ClipItem[];
  } | null;
}

export interface ApiKeyInfo {
  configured: boolean;
  preview: string | null;
  required: boolean;
}

export interface CacheBucketInfo {
  path: string;
  size_bytes: number;
}

export interface SystemStatus {
  status: string;
  service: string;
  platform: string;
  arch: string;
  python_version: string;
  python_executable: string;
  accelerator: string;
  ffmpeg: {
    available: boolean;
    path: string | null;
    version: string | null;
  };
  clips_dir: string;
  storage_dir: string;
  api_keys: Record<string, ApiKeyInfo>;
  caches: Record<string, CacheBucketInfo>;
  total_cache_bytes: number;
}

export interface DesktopBackendInfo {
  url: string;
  port: number;
  managed_by_app: boolean;
  running: boolean;
  python_path?: string | null;
  project_root?: string | null;
  last_error?: string | null;
}

export interface ToastMessage {
  id: string;
  text: string;
  tone?: "default" | "success" | "error";
}

export type SocialPlatformKey = "youtube" | "instagram" | "x" | "tiktok";

export interface SocialAccountStatus {
  platform: SocialPlatformKey;
  app_configured: boolean;
  client_id_preview: string | null;
  client_secret_configured: boolean;
  id_env_key: string;
  secret_env_key: string;
  connected: boolean;
  username: string | null;
  display_name: string | null;
  account_id: string | null;
  connected_at: string | null;
  expires_at: number | null;
  redirect_uri: string;
}

export interface SocialStatusResponse {
  redirect_base: string;
  platforms: Record<SocialPlatformKey, SocialAccountStatus>;
}

export interface GDriveStatus {
  connected: boolean;
  app_configured: boolean;
  username: string | null;
  display_name: string | null;
  connected_at: string | null;
  auto_upload: boolean;
  delete_local: boolean;
  root_folder: string;
  local_clips_bytes: number;
}

export interface PublicationRecord {
  platform: SocialPlatformKey;
  status: "published" | "draft_sent" | "failed";
  post_id?: string | null;
  url?: string | null;
  mode?: string | null;
  privacy_status?: string | null;
  error?: string | null;
  published_at: string;
}

export interface LiveSparkPoint {
  t: number;
  chat: number;
  audio: number;
  fused: number;
}

export interface LiveEventEntry {
  timestamp: string;
  kind: "info" | "chat" | "system" | "trigger" | "rejected" | "rendering" | "saved" | "error" | string;
  message: string;
}

export interface LiveSavedClip {
  index: number;
  title: string;
  virality_score: number;
  duration: number;
  trigger_reason: string;
  project_slug: string;
  thumbnail_url?: string | null;
  video_url?: string | null;
  created_at: string;
  render_seconds: number;
  publications?: PublicationRecord[];
}

export interface LiveTelemetry {
  chat_score: number;
  audio_score: number;
  fused_score: number;
  unique_chatters_10s: number;
  msgs_per_min: number;
  hype_ratio: number;
  audio_rms_db: number;
  is_static_screen: boolean;
  wave_active: boolean;
  warmup_remaining_s: number;
  threshold: number;
}

export interface CampaignPreset {
  id: string;
  title: string;
  campaign_url: string;
  cpm_summary: string;
  platforms: SocialPlatformKey[];
  reference_url: string;
  focus_prompt: string;
  required_hashtags?: string[];
  watermark_path?: string | null;
  watermark_name?: string | null;
  watermark_source_url?: string | null;
  qualifies: string[];
  disqualifies: string[];
  created_at?: string;
  updated_at?: string;
}

export interface CampaignBrowserTab {
  id: string;
  title: string;
  url: string;
  is_campaign_page: boolean;
}

export interface CampaignBrowserStatus {
  running: boolean;
  chrome_installed: boolean;
  cdp_port: number;
  tabs: CampaignBrowserTab[];
}

export interface LiveSessionCreatePayload {
  url: string;
  aspect_ratio: "gaming_split" | "9:16" | "original";
  sensitivity: "low" | "medium" | "high";
  burn_subtitles: boolean;
  cooldown_seconds: number;
  min_ai_score: number;
  user_focus?: string;
  auto_publish?: boolean;
  auto_publish_platforms?: SocialPlatformKey[];
  auto_publish_min_score?: number;
  auto_publish_privacy?: "public" | "unlisted" | "private";
  auto_publish_max_per_hour?: number;
  campaign_id?: string;
  visual_rule_check?: boolean;
}

export interface LiveWatchSession {
  session_id: string;
  platform: "twitch" | "youtube";
  url: string;
  channel: string;
  title: string;
  project_title: string;
  project_slug: string;
  status: "watching" | "clipping" | "stopped" | "error";
  chat_status: string;
  aspect_ratio: "gaming_split" | "9:16" | "original" | string;
  sensitivity: "low" | "medium" | "high" | string;
  burn_subtitles: boolean;
  cooldown_seconds: number;
  min_ai_score: number;
  user_focus?: string | null;
  campaign_id?: string | null;
  campaign_title?: string | null;
  visual_rule_check?: boolean;
  auto_publish?: boolean;
  auto_publish_platforms?: SocialPlatformKey[];
  auto_publish_min_score?: number;
  auto_publish_privacy?: "public" | "unlisted" | "private" | string;
  auto_publish_max_per_hour?: number;
  auto_published_last_hour?: number;
  auto_published_count?: number;
  started_at: string;
  stopped_at?: string | null;
  buffer_seconds: number;
  facecam_locked: boolean;
  total_chat_messages: number;
  candidates_checked: number;
  candidates_rejected: number;
  clips_count: number;
  clips: LiveSavedClip[];
  telemetry: LiveTelemetry;
  sparkline: LiveSparkPoint[];
  events: LiveEventEntry[];
  error?: string | null;
}

export interface DiscoveredLiveStream {
  id: string;
  platform: "twitch" | "youtube";
  channel: string;
  handle: string;
  title: string;
  url: string;
  viewers: number;
  language: string;
  thumbnail_url: string;
  category: string;
}

export interface LiveDiscoverResponse {
  query: string;
  platform: "all" | "twitch" | "youtube";
  language: "all" | "en";
  twitch_category: string;
  twitch_total_viewers: number;
  twitch_count: number;
  youtube_count: number;
  fetched_at: number;
  streams: DiscoveredLiveStream[];
  cached: boolean;
}

export type ActiveView = "library" | "studio" | "new-job" | "queue" | "live";
