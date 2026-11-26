import React, { useEffect, useRef, useState } from 'react';

const API_BASE_URL = 'http://localhost:8000/api/v1';
const CONTROL_HEIGHT = '40px';
const ALLOWED_EXTENSIONS = ['.mp4', '.mov', '.avi', '.mkv'];
// Uncertainty threshold on the top-1 vs top-2 margin. Operational value, not validated.
const LOW_MARGIN_THRESHOLD = 0.15;
// Timeline entries are sampled about every half second; this is the max distance for a match
const FRAME_MATCH_WINDOW_SEC = 0.6;

type TrackingMode = 'multi' | 'single';
type InferenceMode = 'fast' | 'accurate';

// ---------------------------------------------------------------- helpers

function getAuthHeaders(): Record<string, string> {
  const token = localStorage.getItem('token') || localStorage.getItem('access_token');
  return token ? { Authorization: `Bearer ${token}` } : {};
}

function formatFileSize(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function formatDuration(totalSeconds: number): string {
  if (!isFinite(totalSeconds) || totalSeconds <= 0) return '';
  const m = Math.floor(totalSeconds / 60);
  const s = Math.round(totalSeconds % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

/** Escapes a CSV cell: quotes values that contain separators, quotes or line breaks. */
function csvCell(value: unknown): string {
  const text = value === null || value === undefined ? '' : String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function downloadBlob(content: string, mime: string, filename: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  // Give the browser a moment to start the download before releasing the URL
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------- palette

interface Palette {
  text: string;
  muted: string;
  subtle: string;
  accent: string;
  accentText: string;
  accentInfo: string;
  surface: string;
  surfaceAlt: string;
  border: string;
  track: string;
  danger: string;
  dangerBg: string;
  success: string;
  warn: string;
  dropBg: string;
  dropBgActive: string;
  dropBorder: string;
}

const DARK: Palette = {
  text: '#f3f4f6',
  muted: '#9ca3af',
  subtle: '#6b7280',
  accent: '#a855f7',
  accentText: '#c084fc',
  accentInfo: '#38bdf8',
  surface: 'rgba(255, 255, 255, 0.03)',
  surfaceAlt: 'rgba(255, 255, 255, 0.05)',
  border: 'rgba(255, 255, 255, 0.10)',
  track: 'rgba(255, 255, 255, 0.08)',
  danger: '#ef4444',
  dangerBg: 'rgba(239, 68, 68, 0.15)',
  success: '#4ade80',
  warn: '#f59e0b',
  dropBg: 'rgba(255, 255, 255, 0.02)',
  dropBgActive: 'rgba(168, 85, 247, 0.10)',
  dropBorder: 'rgba(168, 85, 247, 0.3)',
};

const LIGHT: Palette = {
  text: '#4a403a',
  muted: '#8a7d75',
  subtle: '#b3a69d',
  accent: '#b279a7',
  accentText: '#b279a7',
  accentInfo: '#3b82f6',
  surface: '#faf6f4',
  surfaceAlt: '#fcf8f6',
  border: '#ebdcd5',
  track: '#efe6e1',
  danger: '#ef4444',
  dangerBg: '#fee2e2',
  success: '#15803d',
  warn: '#d97706',
  dropBg: 'rgba(252, 248, 246, 0.5)',
  dropBgActive: 'rgba(178, 121, 167, 0.10)',
  dropBorder: '#d2b4c8',
};

const CSS = `
  .vu-drop { transition: all 0.2s ease; outline: none; }
  .vu-drop:focus-visible { box-shadow: 0 0 0 3px rgba(168, 85, 247, 0.35); }
  .vu-btn { transition: transform 0.15s ease, box-shadow 0.2s ease, opacity 0.2s ease, background-color 0.2s ease; }
  .vu-btn:not(:disabled):hover { transform: translateY(-1px); }
  .vu-btn:focus-visible { outline: none; box-shadow: 0 0 0 3px rgba(168, 85, 247, 0.35); }
  .vu-face { transition: box-shadow 0.2s ease, border-color 0.2s ease; }
  .vu-fill { transition: width 0.4s ease; }
  .vu-indeterminate {
    position: relative; overflow: hidden;
  }
  .vu-indeterminate::after {
    content: ''; position: absolute; top: 0; bottom: 0; width: 35%;
    background: linear-gradient(90deg, transparent, currentColor, transparent);
    opacity: 0.35; animation: vu-slide 1.4s ease-in-out infinite;
  }
  @keyframes vu-slide { from { left: -35%; } to { left: 100%; } }
  .vu-spinner {
    width: 14px; height: 14px; border-radius: 50%;
    border: 2px solid currentColor; border-top-color: transparent;
    animation: vu-spin 0.8s linear infinite; display: inline-block;
  }
  @keyframes vu-spin { to { transform: rotate(360deg); } }
  @media (prefers-reduced-motion: reduce) {
    .vu-drop, .vu-btn, .vu-face, .vu-fill { transition: none !important; }
    .vu-indeterminate::after, .vu-spinner { animation: none !important; }
  }
`;

// ---------------------------------------------------------------- icons

const UploadIcon: React.FC<{ color: string; size?: number }> = ({ color, size = 28 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="1.8"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden>
    <path d="M12 16V4" />
    <path d="M7 9l5-5 5 5" />
    <path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
  </svg>
);

const FilmIcon: React.FC<{ color: string; size?: number }> = ({ color, size = 22 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="1.8"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden>
    <rect x="3" y="4" width="18" height="16" rx="2" />
    <path d="M7 4v16M17 4v16M3 9h4M3 15h4M17 9h4M17 15h4" />
  </svg>
);

// ---------------------------------------------------------------- controls (defined outside the component)

/** Segmented control with a sliding indicator. */
function Segmented<T extends string>({
  options,
  value,
  onChange,
  disabled,
  p,
}: {
  options: { value: T; label: string; hint?: string }[];
  value: T;
  onChange: (v: T) => void;
  disabled?: boolean;
  p: Palette;
}) {
  const activeIndex = Math.max(0, options.findIndex((o) => o.value === value));
  const count = options.length;
  return (
    <div
      role="radiogroup"
      style={{
        position: 'relative',
        display: 'inline-grid',
        gridTemplateColumns: `repeat(${count}, minmax(0, 1fr))`,
        padding: '4px',
        borderRadius: '12px',
        backgroundColor: p.track,
        opacity: disabled ? 0.7 : 1,
        minWidth: '260px',
      }}
    >
      <div
        aria-hidden
        style={{
          position: 'absolute',
          top: 4,
          bottom: 4,
          left: 4,
          width: `calc((100% - 8px) / ${count})`,
          borderRadius: '9px',
          background: `linear-gradient(135deg, ${p.accent}, ${p.accentInfo})`,
          boxShadow: '0 4px 12px rgba(0,0,0,0.2)',
          transform: `translateX(${activeIndex * 100}%)`,
          transition: 'transform 0.3s cubic-bezier(0.4, 0, 0.2, 1)',
        }}
      />
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={active}
            disabled={disabled}
            onClick={() => !disabled && onChange(opt.value)}
            style={{
              position: 'relative',
              zIndex: 1,
              height: CONTROL_HEIGHT,
              padding: '0 14px',
              border: 'none',
              background: 'transparent',
              cursor: disabled ? 'not-allowed' : 'pointer',
              fontSize: '13px',
              fontWeight: 700,
              color: active ? '#FFFFFF' : p.muted,
              transition: 'color 0.3s ease',
            }}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

/** Pill switch with a label and a short description. */
function ToggleSwitch({
  checked,
  onChange,
  label,
  description,
  p,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  description: string;
  p: Palette;
}) {
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: '14px', flexWrap: 'wrap' }}>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className="vu-btn"
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: '10px',
          height: CONTROL_HEIGHT,
          padding: '0 14px 0 8px',
          borderRadius: '999px',
          border: `1px solid ${checked ? p.success : p.border}`,
          backgroundColor: checked ? 'rgba(74, 222, 128, 0.12)' : 'transparent',
          color: checked ? p.success : p.text,
          cursor: 'pointer',
          fontSize: '13px',
          fontWeight: 700,
        }}
      >
        <span
          style={{
            position: 'relative',
            display: 'inline-block',
            width: '36px',
            height: '20px',
            borderRadius: '999px',
            backgroundColor: checked ? '#16a34a' : p.track,
            transition: 'background-color 0.2s ease',
          }}
        >
          <span
            style={{
              position: 'absolute',
              top: '2px',
              left: checked ? '18px' : '2px',
              width: '16px',
              height: '16px',
              borderRadius: '50%',
              backgroundColor: '#FFFFFF',
              boxShadow: '0 1px 3px rgba(0,0,0,0.3)',
              transition: 'left 0.2s ease',
            }}
          />
        </span>
        <span>{label}</span>
      </button>
      <span style={{ fontSize: '12px', color: p.muted, lineHeight: 1.4, maxWidth: '380px' }}>{description}</span>
    </div>
  );
}

/** Small chip used on face cards and in the summary. */
function Chip({ color, bg, children }: { color: string; bg: string; children: React.ReactNode }) {
  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        padding: '2px 9px',
        borderRadius: '999px',
        fontSize: '10px',
        fontWeight: 800,
        letterSpacing: '0.04em',
        color,
        backgroundColor: bg,
      }}
    >
      {children}
    </span>
  );
}

// ---------------------------------------------------------------- component

export const VideoUpload: React.FC<{ theme?: 'light' | 'dark' }> = ({ theme = 'dark' }) => {
  const isDark = theme === 'dark';
  const p = isDark ? DARK : LIGHT;

  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoMeta, setVideoMeta] = useState<{ duration: number; width: number; height: number } | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const [trackingMode, setTrackingMode] = useState<TrackingMode>('multi');
  const [targetFaceId, setTargetFaceId] = useState<number>(0);
  const [availableFaceIds, setAvailableFaceIds] = useState<number[]>([]);
  const [isDetecting, setIsDetecting] = useState<boolean>(false);
  const [detectError, setDetectError] = useState<string | null>(null);

  const [inferenceMode, setInferenceMode] = useState<InferenceMode>('fast');
  const [useTta, setUseTta] = useState<boolean>(false);

  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [elapsedSec, setElapsedSec] = useState<number>(0);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [videoData, setVideoData] = useState<any | null>(null);
  const [currentTime, setCurrentTime] = useState<number>(0);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Release the object URL when it changes or the component unmounts
  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  // Elapsed time while the backend is processing (long videos can take minutes)
  useEffect(() => {
    if (!isProcessing) return;
    const started = Date.now();
    setElapsedSec(0);
    const id = window.setInterval(() => setElapsedSec(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => window.clearInterval(id);
  }, [isProcessing]);

  // ------------------------------------------------------------ face scan

  const detectFaces = async (file: File) => {
    setIsDetecting(true);
    setDetectError(null);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch(`${API_BASE_URL}/detect-faces`, {
        method: 'POST',
        headers: getAuthHeaders(),
        body: formData,
      });
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        setDetectError(data.detail || 'Could not scan the video for faces.');
        return;
      }

      const ids: number[] = (data.available_faces || []).map((f: any) => Number(f.face_id));
      setAvailableFaceIds(ids);
      if (ids.length > 0 && !ids.includes(targetFaceId)) setTargetFaceId(ids[0]);
      if (ids.length === 0) setDetectError('No faces found in the first 15 seconds of the video.');
    } catch (err) {
      console.error('Failed to detect faces:', err);
      setDetectError('Could not reach the server.');
    } finally {
      setIsDetecting(false);
    }
  };

  // ------------------------------------------------------------ selection

  const selectVideo = async (file: File) => {
    const dot = file.name.lastIndexOf('.');
    const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : '';
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      setFileError('Unsupported format. Please choose MP4, MOV, AVI or MKV.');
      return;
    }

    setFileError(null);
    setSubmitError(null);
    setVideoFile(file);
    setVideoUrl(URL.createObjectURL(file));
    setVideoMeta(null);
    setVideoData(null);
    setAvailableFaceIds([]);
    setDetectError(null);
    setCurrentTime(0);

    if (trackingMode === 'single') await detectFaces(file);
  };

  const clearVideo = () => {
    setVideoFile(null);
    setVideoUrl(null);
    setVideoMeta(null);
    setVideoData(null);
    setAvailableFaceIds([]);
    setTargetFaceId(0);
    setDetectError(null);
    setCurrentTime(0);
    setFileError(null);
    setSubmitError(null);
  };

  const openFileDialog = () => {
    if (fileInputRef.current) {
      fileInputRef.current.value = ''; // allow choosing the same file again
      fileInputRef.current.click();
    }
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) selectVideo(file);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) selectVideo(file);
  };

  const handleModeChange = async (next: TrackingMode) => {
    setTrackingMode(next);
    if (next === 'single' && videoFile && availableFaceIds.length === 0) {
      await detectFaces(videoFile);
    }
  };

  // ------------------------------------------------------------ analysis

  const handleVideoSubmit = async () => {
    if (!videoFile || isProcessing) return;

    setIsProcessing(true);
    setSubmitError(null);
    const formData = new FormData();
    formData.append('file', videoFile);
    formData.append('mode', trackingMode);
    formData.append('target_face_id', String(targetFaceId));
    formData.append('use_tta', String(useTta));
    formData.append('inference_mode', inferenceMode);

    try {
      const response = await fetch(`${API_BASE_URL}/video`, {
        method: 'POST',
        headers: getAuthHeaders(),
        body: formData,
      });
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        setSubmitError(data.detail || 'Video analysis failed.');
        return;
      }
      setVideoData(data);
    } catch (err) {
      console.error('Failed to process video emotions:', err);
      setSubmitError('Could not reach the server.');
    } finally {
      setIsProcessing(false);
    }
  };

  // ------------------------------------------------------------ export

  const baseName = videoFile ? videoFile.name.replace(/\.[^.]+$/, '') : 'video';

  const handleExportJSON = () => {
    if (!videoData) return;
    downloadBlob(JSON.stringify(videoData, null, 2), 'application/json', `${baseName}_analytics.json`);
  };

  const handleExportCSV = () => {
    if (!videoData?.timeline) return;

    const headers = [
      'Timestamp (s)',
      'Frame',
      'Face ID',
      'Dominant emotion',
      'Confidence (%)',
      'Margin',
      'Valence (heuristic)',
      'Arousal (heuristic)',
      'Geometry available',
      'Inference mode',
    ];

    const rows: unknown[][] = [];
    videoData.timeline.forEach((item: any) => {
      (item.faces || []).forEach((face: any) => {
        rows.push([
          item.timestamp_sec,
          item.frame_number,
          face.face_id,
          face.dominant_emotion,
          face.confidence !== undefined ? (Number(face.confidence) * 100).toFixed(1) : '',
          face.margin !== undefined ? Number(face.margin).toFixed(3) : '',
          face.valence != null ? Number(face.valence).toFixed(4) : '',
          face.arousal != null ? Number(face.arousal).toFixed(4) : '',
          face.geometry_available === undefined ? '' : face.geometry_available ? 'yes' : 'no',
          videoData.inference_mode ?? '',
        ]);
      });
    });

    const csv = [headers, ...rows].map((r) => r.map(csvCell).join(',')).join('\n');
    downloadBlob('\uFEFF' + csv, 'text/csv;charset=utf-8', `${baseName}_summary.csv`);
  };

  // ------------------------------------------------------------ frame lookup and overlay

  /** Timeline entry closest to the current playback time (within the match window). */
  const currentFrame = (() => {
    if (!videoData?.timeline?.length) return null;
    let best: any = null;
    let bestDiff = Infinity;
    for (const item of videoData.timeline) {
      const diff = Math.abs(item.timestamp_sec - currentTime);
      if (diff < bestDiff) {
        best = item;
        bestDiff = diff;
      }
    }
    return best && bestDiff <= FRAME_MATCH_WINDOW_SEC ? best : null;
  })();

  // Draw boxes on a canvas whose pixel size matches the video. The wrapper has the video's aspect ratio,
  // so the canvas and the video line up exactly.
  useEffect(() => {
    const canvas = overlayRef.current;
    if (!canvas || !videoMeta) return;
    canvas.width = videoMeta.width;
    canvas.height = videoMeta.height;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!currentFrame?.faces) return;

    currentFrame.faces.forEach((face: any) => {
      if (!face.bounding_box || face.bounding_box.length !== 4) return;
      const [x, y, w, h] = face.bounding_box;
      const isTarget = trackingMode === 'single' && face.face_id === targetFaceId;
      const isDimmed = trackingMode === 'single' && !isTarget;

      const color = isDimmed
        ? 'rgba(156, 163, 175, 0.4)'
        : isTarget
        ? p.accentInfo
        : p.success;
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(3, canvas.width / 200);
      ctx.strokeRect(x, y, w, h);

      if (isDimmed) return; // keep the frame clean for non-target faces in single mode

      const pct = face.confidence != null ? (Number(face.confidence) * 100).toFixed(0) : '';
      const label = `ID ${face.face_id} · ${String(face.dominant_emotion).toUpperCase()}${pct ? ` ${pct}%` : ''}`;
      ctx.font = `bold ${Math.max(14, Math.round(canvas.width / 60))}px Inter, sans-serif`;
      const textWidth = ctx.measureText(label).width;
      const boxH = Math.max(22, Math.round(canvas.width / 40));
      const boxY = y - boxH > 0 ? y - boxH : y;
      ctx.fillStyle = color;
      ctx.fillRect(x, boxY, textWidth + 16, boxH);
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(label, x + 8, boxY + boxH - 7);
    });
  }, [currentFrame, videoMeta, trackingMode, targetFaceId, p.accentInfo, p.success]);

  // ------------------------------------------------------------ derived values

  const fileExtLabel = videoFile ? videoFile.name.slice(videoFile.name.lastIndexOf('.') + 1).toUpperCase() : '';
  const summary = videoData?.summary;
  const geometryShare =
    summary && summary.faces_analyzed > 0
      ? Math.round((summary.faces_with_geometry / summary.faces_analyzed) * 100)
      : null;
  const uncertainFaces = videoData?.timeline
    ? videoData.timeline.reduce(
        (acc: number, item: any) =>
          acc + (item.faces || []).filter((f: any) => typeof f.margin === 'number' && f.margin < LOW_MARGIN_THRESHOLD).length,
        0
      )
    : 0;

  const selectChevron = `url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8'><path d='M1 1l5 5 5-5' stroke='${encodeURIComponent(
    p.accentText
  )}' stroke-width='2' fill='none' stroke-linecap='round' stroke-linejoin='round'/></svg>")`;

  const sectionLabel: React.CSSProperties = {
    fontSize: '11px',
    fontWeight: 800,
    letterSpacing: '0.08em',
    textTransform: 'uppercase',
    color: p.muted,
  };

  // ------------------------------------------------------------ render

  return (
    <div
      style={{
        backgroundColor: isDark ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.85)',
        backdropFilter: 'blur(20px)',
        borderRadius: '24px',
        padding: '28px',
        boxSizing: 'border-box',
        boxShadow: isDark
          ? '0 25px 50px rgba(0, 0, 0, 0.6), 0 0 30px rgba(168, 85, 247, 0.08), inset 0 1px 0 rgba(255,255,255,0.08)'
          : '0 20px 40px rgba(180, 160, 150, 0.12)',
        border: isDark ? '1px solid rgba(168, 85, 247, 0.25)' : '1px solid rgba(255, 255, 255, 0.9)',
        display: 'grid',
        gridTemplateColumns: videoData ? 'minmax(0, 1.3fr) minmax(0, 1fr)' : 'minmax(0, 1fr)',
        gap: '28px',
        transition: 'all 0.4s ease',
      }}
    >
      <style>{CSS}</style>

      {/* Left: upload, player, controls */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px', minWidth: 0 }}>
        <h3 style={{ margin: 0, color: p.text, fontSize: '20px', fontWeight: 800 }}>
          Video Emotion Analysis 🎥
        </h3>

        <input
          ref={fileInputRef}
          type="file"
          accept=".mp4,.mov,.avi,.mkv,video/mp4,video/quicktime,video/x-msvideo,video/x-matroska"
          onChange={handleFileInputChange}
          style={{ display: 'none' }}
        />

        {!videoFile ? (
          <div
            role="button"
            tabIndex={0}
            className="vu-drop"
            onClick={openFileDialog}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                openFileDialog();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            style={{
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              gap: '10px',
              padding: '36px 20px',
              textAlign: 'center',
              borderRadius: '18px',
              border: `2px dashed ${isDragging ? p.accent : p.dropBorder}`,
              backgroundColor: isDragging ? p.dropBgActive : p.dropBg,
              cursor: 'pointer',
            }}
          >
            <div
              style={{
                width: '60px',
                height: '60px',
                borderRadius: '50%',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                backgroundColor: isDark ? 'rgba(168, 85, 247, 0.15)' : 'rgba(178, 121, 167, 0.15)',
              }}
            >
              <UploadIcon color={p.accentText} />
            </div>
            <div style={{ fontSize: '15px', fontWeight: 700, color: p.text }}>
              {isDragging ? 'Drop the video here' : 'Drag & drop a video here'}
            </div>
            <div style={{ fontSize: '13px', color: p.muted }}>
              or <span style={{ color: p.accentText, fontWeight: 700, textDecoration: 'underline' }}>browse files</span>
            </div>
            <div style={{ fontSize: '12px', color: p.subtle }}>MP4, MOV, AVI or MKV</div>
          </div>
        ) : (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '14px',
              padding: '14px 16px',
              borderRadius: '16px',
              border: `1px solid ${isDark ? 'rgba(168, 85, 247, 0.3)' : p.border}`,
              backgroundColor: p.surface,
            }}
          >
            <div
              style={{
                width: '46px',
                height: '46px',
                borderRadius: '12px',
                flexShrink: 0,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                backgroundColor: isDark ? 'rgba(168, 85, 247, 0.15)' : 'rgba(178, 121, 167, 0.15)',
              }}
            >
              <FilmIcon color={p.accentText} />
            </div>

            <div style={{ flex: 1, minWidth: 0 }}>
              <div
                title={videoFile.name}
                style={{
                  fontSize: '14px',
                  fontWeight: 700,
                  color: p.text,
                  whiteSpace: 'nowrap',
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                }}
              >
                {videoFile.name}
              </div>
              <div style={{ fontSize: '12px', color: p.muted, marginTop: '3px' }}>
                {[
                  formatFileSize(videoFile.size),
                  fileExtLabel,
                  videoMeta ? formatDuration(videoMeta.duration) : '',
                  videoMeta ? `${videoMeta.width}×${videoMeta.height}` : '',
                ]
                  .filter(Boolean)
                  .join('  ·  ')}
              </div>
            </div>

            <button
              type="button"
              className="vu-btn"
              onClick={openFileDialog}
              style={{
                height: '36px',
                padding: '0 14px',
                borderRadius: '10px',
                border: `1px solid ${p.border}`,
                backgroundColor: 'transparent',
                color: p.text,
                fontSize: '12px',
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              Replace
            </button>
            <button
              type="button"
              className="vu-btn"
              onClick={clearVideo}
              aria-label="Remove video"
              title="Remove video"
              style={{
                width: '36px',
                height: '36px',
                borderRadius: '10px',
                border: 'none',
                backgroundColor: p.dangerBg,
                color: p.danger,
                fontSize: '15px',
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              ✕
            </button>
          </div>
        )}

        {fileError && (
          <div role="alert" style={{ fontSize: '13px', color: p.danger, fontWeight: 600 }}>
            {fileError}
          </div>
        )}

        {/* Player with an overlay that has the same aspect ratio as the video */}
        {videoUrl && (
          <div
            style={{
              position: 'relative',
              width: '100%',
              aspectRatio: videoMeta ? `${videoMeta.width} / ${videoMeta.height}` : '16 / 9',
              maxHeight: '460px',
              backgroundColor: '#000000',
              borderRadius: '16px',
              overflow: 'hidden',
              border: `1px solid ${isDark ? 'rgba(255,255,255,0.1)' : p.border}`,
            }}
          >
            <video
              ref={videoRef}
              src={videoUrl}
              controls
              playsInline
              preload="auto"
              onLoadedMetadata={(e) =>
                setVideoMeta({
                  duration: e.currentTarget.duration,
                  width: e.currentTarget.videoWidth,
                  height: e.currentTarget.videoHeight,
                })
              }
              onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
              onSeeked={(e) => setCurrentTime(e.currentTarget.currentTime)}
              style={{ width: '100%', height: '100%', display: 'block', objectFit: 'contain' }}
            />
            <canvas
              ref={overlayRef}
              aria-hidden
              style={{
                position: 'absolute',
                inset: 0,
                width: '100%',
                height: '100%',
                pointerEvents: 'none',
              }}
            />
          </div>
        )}

        {/* Controls */}
        <div
          style={{
            display: 'flex',
            flexDirection: 'column',
            gap: '18px',
            padding: '18px',
            borderRadius: '16px',
            backgroundColor: p.surface,
            border: `1px solid ${isDark ? 'rgba(168, 85, 247, 0.2)' : p.border}`,
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            <span style={sectionLabel}>Tracking</span>
            <Segmented<TrackingMode>
              value={trackingMode}
              onChange={handleModeChange}
              disabled={isProcessing}
              p={p}
              options={[
                { value: 'multi', label: 'All faces' },
                { value: 'single', label: 'Single target' },
              ]}
            />
          </div>

          {trackingMode === 'single' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', paddingTop: '14px', borderTop: `1px solid ${p.border}` }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
                <span style={{ fontSize: '13px', fontWeight: 600, color: p.muted }}>Target face</span>
                <select
                  value={targetFaceId}
                  disabled={availableFaceIds.length === 0 || isProcessing}
                  onChange={(e) => setTargetFaceId(Number(e.target.value))}
                  style={{
                    height: CONTROL_HEIGHT,
                    minWidth: '210px',
                    padding: '0 40px 0 14px',
                    borderRadius: '10px',
                    border: `1px solid ${isDark ? 'rgba(168, 85, 247, 0.4)' : p.border}`,
                    backgroundColor: isDark ? '#1a1f35' : '#FFFFFF',
                    backgroundImage: selectChevron,
                    backgroundRepeat: 'no-repeat',
                    backgroundPosition: 'right 14px center',
                    appearance: 'none',
                    WebkitAppearance: 'none',
                    color: p.accentText,
                    fontSize: '13px',
                    fontWeight: 700,
                    cursor: 'pointer',
                    outline: 'none',
                  }}
                >
                  {availableFaceIds.length > 0 ? (
                    availableFaceIds.map((id) => (
                      <option key={id} value={id}>
                        Face ID {id}
                      </option>
                    ))
                  ) : (
                    <option value={0}>{videoFile ? 'No faces found' : 'Upload a video first'}</option>
                  )}
                </select>
                <button
                  type="button"
                  className="vu-btn"
                  onClick={() => videoFile && detectFaces(videoFile)}
                  disabled={!videoFile || isDetecting || isProcessing}
                  style={{
                    height: CONTROL_HEIGHT,
                    padding: '0 16px',
                    borderRadius: '10px',
                    border: `1px solid ${p.border}`,
                    backgroundColor: 'transparent',
                    color: p.text,
                    cursor: !videoFile || isDetecting || isProcessing ? 'not-allowed' : 'pointer',
                    opacity: !videoFile || isDetecting || isProcessing ? 0.5 : 1,
                    fontSize: '13px',
                    fontWeight: 600,
                  }}
                >
                  {isDetecting ? (
                    <>
                      <span className="vu-spinner" aria-hidden /> Scanning…
                    </>
                  ) : (
                    'Rescan faces'
                  )}
                </button>
              </div>
              <span style={{ fontSize: '12px', color: p.muted }}>
                Faces are listed from the first 15 seconds of the video.
              </span>
              {detectError && <span style={{ fontSize: '12px', color: p.warn, fontWeight: 600 }}>{detectError}</span>}
            </div>
          )}

          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', paddingTop: '14px', borderTop: `1px solid ${p.border}` }}>
            <span style={sectionLabel}>Model</span>
            <Segmented<InferenceMode>
              value={inferenceMode}
              onChange={setInferenceMode}
              disabled={isProcessing}
              p={p}
              options={[
                { value: 'fast', label: 'Fast' },
                { value: 'accurate', label: 'Accurate (ensemble)' },
              ]}
            />
            <span style={{ fontSize: '12px', color: p.muted }}>
              {inferenceMode === 'accurate'
                ? 'Averages three models. Noticeably slower on long videos.'
                : 'Single model. Recommended for long videos.'}
            </span>
          </div>

          <div style={{ paddingTop: '14px', borderTop: `1px solid ${p.border}` }}>
            <ToggleSwitch
              checked={useTta}
              onChange={setUseTta}
              label="Test-time augmentation"
              description="Averages the original and the mirrored frame. Slower, but more stable."
              p={p}
            />
          </div>
        </div>

        {/* Primary action with progress */}
        <button
          type="button"
          className="vu-btn"
          onClick={handleVideoSubmit}
          disabled={isProcessing || isDetecting || !videoFile}
          style={{
            height: '52px',
            padding: '0 20px',
            backgroundColor: isProcessing ? (isDark ? 'rgba(255,255,255,0.05)' : '#e0d6d1') : p.accent,
            color: isProcessing ? p.muted : '#FFFFFF',
            border: 'none',
            borderRadius: '14px',
            fontWeight: 800,
            fontSize: '15px',
            letterSpacing: '0.02em',
            cursor: isProcessing || isDetecting || !videoFile ? 'not-allowed' : 'pointer',
            opacity: !videoFile ? 0.55 : 1,
            boxShadow: isDark && !isProcessing ? '0 0 20px rgba(168, 85, 247, 0.4)' : '0 8px 20px rgba(178, 121, 167, 0.3)',
          }}
        >
          {isProcessing ? (
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '10px' }}>
              <span className="vu-spinner" aria-hidden /> Analyzing video… {formatDuration(elapsedSec)}
            </span>
          ) : (
            'Run video emotion analysis ⚡'
          )}
        </button>

        {isProcessing && (
          <div>
            <div
              className="vu-indeterminate"
              style={{ height: '6px', borderRadius: '999px', backgroundColor: p.track, color: p.accent }}
            />
            <span style={{ display: 'block', marginTop: '8px', fontSize: '12px', color: p.muted }}>
              Long videos can take several minutes. You can keep this tab open.
            </span>
          </div>
        )}

        {submitError && (
          <div role="alert" style={{ fontSize: '13px', color: p.danger, fontWeight: 600 }}>
            {submitError}
          </div>
        )}
      </div>

      {/* Right: results */}
      {videoData && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '18px', minWidth: 0, maxHeight: '820px', overflowY: 'auto', paddingRight: '4px' }}>
          {/* Summary */}
          <div
            style={{
              padding: '18px',
              borderRadius: '16px',
              backgroundColor: p.surface,
              border: `1px solid ${isDark ? 'rgba(168, 85, 247, 0.2)' : p.border}`,
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: '12px', marginBottom: '12px', flexWrap: 'wrap' }}>
              <h4 style={{ margin: 0, color: p.text, fontSize: '15px', fontWeight: 800 }}>Video summary</h4>
              <Chip color={p.accentText} bg={isDark ? 'rgba(192,132,252,0.15)' : 'rgba(178,121,167,0.15)'}>
                {videoData.inference_mode === 'accurate' ? 'ENSEMBLE' : 'SINGLE MODEL'}
              </Chip>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '10px' }}>
              {[
                { label: 'Dominant emotion', value: summary?.dominant_emotion ?? '—', capitalize: true },
                { label: 'Frames analyzed', value: summary?.total_frames_analyzed ?? '—' },
                { label: 'Faces analyzed', value: summary?.faces_analyzed ?? '—' },
                { label: 'With landmarks', value: geometryShare === null ? '—' : `${geometryShare}%` },
                { label: 'Uncertain detections', value: uncertainFaces },
                { label: 'TTA', value: videoData.use_tta ? 'ON' : 'OFF' },
              ].map((item) => (
                <div
                  key={item.label}
                  style={{ padding: '10px 12px', borderRadius: '12px', backgroundColor: p.surfaceAlt, border: `1px solid ${p.border}` }}
                >
                  <div style={{ fontSize: '11px', color: p.muted, marginBottom: '2px' }}>{item.label}</div>
                  <div
                    style={{
                      fontSize: '15px',
                      fontWeight: 700,
                      color: p.text,
                      textTransform: item.capitalize ? 'capitalize' : 'none',
                    }}
                  >
                    {item.value}
                  </div>
                </div>
              ))}
            </div>

            <div style={{ display: 'flex', gap: '10px', marginTop: '14px' }}>
              <button
                type="button"
                className="vu-btn"
                onClick={handleExportJSON}
                style={{ flex: 1, height: CONTROL_HEIGHT, backgroundColor: '#1d4ed8', color: '#FFFFFF', border: 'none', borderRadius: '10px', fontWeight: 700, fontSize: '13px', cursor: 'pointer' }}
              >
                Export JSON
              </button>
              <button
                type="button"
                className="vu-btn"
                onClick={handleExportCSV}
                style={{ flex: 1, height: CONTROL_HEIGHT, backgroundColor: '#15803d', color: '#FFFFFF', border: 'none', borderRadius: '10px', fontWeight: 700, fontSize: '13px', cursor: 'pointer' }}
              >
                Export CSV
              </button>
            </div>
          </div>

          {/* Current frame */}
          <div
            style={{
              padding: '18px',
              borderRadius: '16px',
              backgroundColor: p.surface,
              border: `1px solid ${isDark ? 'rgba(168, 85, 247, 0.2)' : p.border}`,
              display: 'flex',
              flexDirection: 'column',
              gap: '14px',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: '12px', flexWrap: 'wrap' }}>
              <h4 style={{ margin: 0, color: p.text, fontSize: '15px', fontWeight: 800 }}>
                Current frame · {currentFrame?.faces?.length ?? 0} face(s)
              </h4>
              <span style={{ fontSize: '12px', color: p.muted }}>
                {currentTime.toFixed(2)} s · frame {currentFrame?.frame_number ?? '—'}
              </span>
            </div>

            {currentFrame?.faces?.length ? (
              currentFrame.faces.map((face: any) => {
                const isTarget = trackingMode === 'single' && face.face_id === targetFaceId;
                const isUncertain = typeof face.margin === 'number' && face.margin < LOW_MARGIN_THRESHOLD;
                const noLandmarks = face.geometry_available === false;
                const probs = Object.entries((face.probabilities || {}) as Record<string, number>).sort((a, b) => b[1] - a[1]);

                return (
                  <div
                    key={face.face_id}
                    className="vu-face"
                    style={{
                      padding: '16px',
                      borderRadius: '16px',
                      backgroundColor: isTarget ? (isDark ? 'rgba(56, 189, 248, 0.08)' : '#eff6ff') : p.surfaceAlt,
                      border: isTarget ? `2px solid ${p.accentInfo}` : `1px solid ${p.border}`,
                      boxShadow: isTarget ? `0 0 20px ${isDark ? 'rgba(56,189,248,0.2)' : 'rgba(59,130,246,0.15)'}` : 'none',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '12px', marginBottom: '12px' }}>
                      <div style={{ minWidth: 0 }}>
                        <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', marginBottom: '6px' }}>
                          <Chip color={p.accentText} bg={isDark ? 'rgba(192,132,252,0.15)' : 'rgba(178,121,167,0.15)'}>
                            FACE {face.face_id}
                          </Chip>
                          {isTarget && <Chip color="#FFFFFF" bg={p.accentInfo}>TARGET</Chip>}
                          {isUncertain && <Chip color="#FFFFFF" bg={p.warn}>UNCERTAIN</Chip>}
                          {noLandmarks && <Chip color={p.warn} bg="rgba(245,158,11,0.15)">VISUAL ONLY</Chip>}
                        </div>
                        <strong style={{ fontSize: '18px', color: p.text, textTransform: 'capitalize', fontWeight: 800 }}>
                          {face.dominant_emotion}
                        </strong>
                      </div>
                      <div style={{ textAlign: 'right', flexShrink: 0 }}>
                        <span style={{ fontSize: '11px', color: p.muted, display: 'block' }}>Confidence</span>
                        <strong style={{ fontSize: '15px', color: p.text, fontWeight: 700 }}>
                          {(Number(face.confidence) * 100).toFixed(1)}%
                        </strong>
                        {typeof face.margin === 'number' && (
                          <span style={{ display: 'block', fontSize: '11px', color: p.muted, marginTop: '2px' }}>
                            margin {Number(face.margin).toFixed(2)}
                          </span>
                        )}
                      </div>
                    </div>

                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '10px', marginBottom: '14px' }}>
                      {[
                        { label: 'Valence', value: face.valence },
                        { label: 'Arousal', value: face.arousal },
                      ].map((m) => (
                        <div key={m.label} style={{ padding: '10px', borderRadius: '12px', backgroundColor: p.surface, border: `1px solid ${p.border}` }}>
                          <div style={{ fontSize: '11px', color: p.muted, marginBottom: '2px' }}>{m.label} (heuristic)</div>
                          <div style={{ fontSize: '15px', fontWeight: 700, color: p.text }}>
                            {m.value != null ? Number(m.value).toFixed(2) : 'N/A'}
                          </div>
                        </div>
                      ))}
                    </div>

                    {probs.length > 0 && (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', paddingTop: '12px', borderTop: `1px solid ${p.border}` }}>
                        {probs.map(([emotion, prob]) => {
                          const isDom = emotion === face.dominant_emotion;
                          return (
                            <div key={emotion}>
                              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: isDom ? p.text : p.muted, fontWeight: isDom ? 700 : 500, textTransform: 'capitalize', marginBottom: '3px' }}>
                                <span>{emotion}</span>
                                <span>{(prob * 100).toFixed(1)}%</span>
                              </div>
                              <div style={{ height: '6px', borderRadius: '3px', backgroundColor: p.track, overflow: 'hidden' }}>
                                <div
                                  className="vu-fill"
                                  style={{
                                    width: `${prob * 100}%`,
                                    height: '100%',
                                    borderRadius: '3px',
                                    backgroundColor: isDom ? p.accentInfo : p.accent,
                                  }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                );
              })
            ) : (
              <span style={{ fontSize: '13px', color: p.muted, fontStyle: 'italic' }}>
                No faces detected near this timestamp.
              </span>
            )}
          </div>
        </div>
      )}
    </div>
  );
};