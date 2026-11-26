import React, { useEffect, useRef, useState } from 'react';

const API_BASE_URL = 'http://localhost:8000/api/v1';
const ALLOWED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp'];
const ALLOWED_IMAGE_MIMES = ['image/jpeg', 'image/png', 'image/webp'];
const MAX_IMAGE_SIZE_BYTES = 20 * 1024 * 1024; // 20 MB per image

// Shown next to the consent checkbox. Keep in sync with CONSENT_VERSION on the backend.
const CONSENT_TEXT =
  'I agree that my photos are processed for emotion analysis and stored in my account. ' +
  'They stay private unless I make them public. I can delete them at any time.';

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

function isAllowedImageFile(file: File): boolean {
  const dot = file.name.lastIndexOf('.');
  const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : '';
  return ALLOWED_IMAGE_EXTENSIONS.includes(ext) || ALLOWED_IMAGE_MIMES.includes(file.type.toLowerCase());
}

// ---------------------------------------------------------------- types

export interface ImageUploadProps {
  onAnalysisComplete?: (data: any) => void;
  theme?: 'light' | 'dark';
}

interface ModalItem {
  result: any;
  /** Local object URL of a photo uploaded in this session */
  previewUrl?: string;
  /** Id of a stored photo to load from the server (no local preview available) */
  serverPhotoId?: number;
  /** True for photos from the current batch: their visibility can be changed here */
  editable?: boolean;
}

interface Palette {
  text: string;
  muted: string;
  subtle: string;
  accent: string;
  accentText: string;
  surface: string;
  surfaceAlt: string;
  border: string;
  track: string;
  chipBg: string;
  successBg: string;
  successText: string;
  success: string;
  danger: string;
  dangerBg: string;
  warn: string;
  overlay: string;
  modalBg: string;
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
  surface: 'rgba(255, 255, 255, 0.03)',
  surfaceAlt: 'rgba(255, 255, 255, 0.05)',
  border: 'rgba(255, 255, 255, 0.10)',
  track: 'rgba(255, 255, 255, 0.07)',
  chipBg: 'rgba(255, 255, 255, 0.08)',
  successBg: 'rgba(22, 163, 74, 0.18)',
  successText: '#86efac',
  success: '#16a34a',
  danger: '#ef4444',
  dangerBg: 'rgba(239, 68, 68, 0.12)',
  warn: '#f59e0b',
  overlay: 'rgba(0, 0, 0, 0.65)',
  modalBg: '#0d111c',
  dropBg: 'rgba(255, 255, 255, 0.02)',
  dropBgActive: 'rgba(168, 85, 247, 0.10)',
  dropBorder: 'rgba(168, 85, 247, 0.35)',
};

const LIGHT: Palette = {
  text: '#4a403a',
  muted: '#8a7d75',
  subtle: '#b3a69d',
  accent: '#b279a7',
  accentText: '#b279a7',
  surface: '#fcf8f6',
  surfaceAlt: '#f4ece8',
  border: '#ebdcd5',
  track: '#efe6e1',
  chipBg: '#efe6e1',
  successBg: '#dcfce7',
  successText: '#15803d',
  success: '#16a34a',
  danger: '#ef4444',
  dangerBg: '#fee2e2',
  warn: '#d97706',
  overlay: 'rgba(40, 30, 25, 0.45)',
  modalBg: '#ffffff',
  dropBg: 'rgba(252, 248, 246, 0.6)',
  dropBgActive: 'rgba(178, 121, 167, 0.10)',
  dropBorder: '#d2b4c8',
};

const CSS = `
  .iu-card {
    border-radius: 16px;
    padding: 16px;
    cursor: pointer;
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease, background-color 0.2s ease;
    outline: none;
  }
  .iu-card:hover, .iu-card:focus-visible {
    transform: translateY(-3px);
    border-color: var(--iu-accent) !important;
    box-shadow: 0 10px 24px var(--iu-glow);
  }
  .iu-card.iu-card-error { cursor: default; }
  .iu-card.iu-card-error:hover { transform: none; box-shadow: none; }
  .iu-similar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 10px 14px;
    border-radius: 12px;
    cursor: pointer;
    outline: none;
    transition: transform 0.15s ease, border-color 0.15s ease, background-color 0.15s ease;
  }
  .iu-similar:hover, .iu-similar:focus-visible {
    transform: translateX(4px);
    border-color: var(--iu-accent) !important;
    background-color: var(--iu-hover) !important;
  }
  .iu-drop { transition: all 0.2s ease; outline: none; }
  .iu-drop:focus-visible { box-shadow: 0 0 0 3px var(--iu-accent-soft); }
  .iu-btn { transition: transform 0.15s ease, box-shadow 0.2s ease, opacity 0.2s ease; }
  .iu-btn:not(:disabled):hover { transform: translateY(-1px); }
  .iu-btn:focus-visible { outline: none; box-shadow: 0 0 0 3px var(--iu-accent-soft); }
  .iu-spinner {
    width: 14px; height: 14px; border-radius: 50%;
    border: 2px solid currentColor; border-top-color: transparent;
    animation: iu-spin 0.8s linear infinite; display: inline-block;
  }
  @keyframes iu-spin { to { transform: rotate(360deg); } }
  @keyframes iu-fade { from { opacity: 0; } to { opacity: 1; } }
  @keyframes iu-pop { from { opacity: 0; transform: scale(0.97) translateY(6px); } to { opacity: 1; transform: none; } }
  .iu-overlay { animation: iu-fade 0.2s ease; }
  .iu-modal { animation: iu-pop 0.25s ease; }
  @media (prefers-reduced-motion: reduce) {
    .iu-card, .iu-similar, .iu-drop, .iu-btn, .iu-overlay, .iu-modal { transition: none !important; animation: none !important; }
    .iu-card:hover, .iu-similar:hover, .iu-card:focus-visible, .iu-similar:focus-visible { transform: none !important; }
  }
`;

// ---------------------------------------------------------------- small components

/** Loads a stored photo through the API with the Authorization header (a plain <img> cannot send it). */
const AuthImage: React.FC<{
  photoId: number;
  alt?: string;
  style?: React.CSSProperties;
  fallback?: React.ReactNode;
  onLoad?: React.ReactEventHandler<HTMLImageElement>;
}> = ({ photoId, alt = 'photo', style, fallback = null, onLoad }) => {
  const [url, setUrl] = useState<string | null>(null);
  const [failed, setFailed] = useState<boolean>(false);

  useEffect(() => {
    let objectUrl: string | null = null;
    let cancelled = false;
    setUrl(null);
    setFailed(false);

    fetch(`${API_BASE_URL}/photos/${photoId}/image`, { headers: getAuthHeaders() })
      .then((r) => {
        if (!r.ok) throw new Error('Image request failed');
        return r.blob();
      })
      .then((blob) => {
        if (cancelled) return;
        objectUrl = URL.createObjectURL(blob);
        setUrl(objectUrl);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });

    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [photoId]);

  if (failed) return <>{fallback}</>;
  if (!url) return <div style={{ ...style, backgroundColor: 'rgba(255,255,255,0.06)' }} />;
  return <img src={url} alt={alt} style={style} onLoad={onLoad} />;
};

const UploadIcon: React.FC<{ color: string; size?: number }> = ({ color, size = 28 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="1.8"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden>
    <path d="M12 16V4" />
    <path d="M7 9l5-5 5 5" />
    <path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
  </svg>
);

const ImageIcon: React.FC<{ color: string; size?: number }> = ({ color, size = 14 }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="2"
    strokeLinecap="round" strokeLinejoin="round" style={{ flexShrink: 0 }} aria-hidden>
    <rect x="3" y="3" width="18" height="18" rx="3" />
    <circle cx="9" cy="9" r="1.5" />
    <path d="M21 15l-5-5L5 21" />
  </svg>
);

const VisibilityBadge: React.FC<{ isPublic: boolean | null | undefined; p: Palette }> = ({ isPublic, p }) => (
  <span
    style={{
      display: 'inline-flex',
      alignItems: 'center',
      gap: '4px',
      padding: '3px 9px',
      borderRadius: '999px',
      fontSize: '10px',
      fontWeight: 800,
      letterSpacing: '0.05em',
      backgroundColor: isPublic ? p.successBg : p.chipBg,
      color: isPublic ? p.successText : p.muted,
    }}
  >
    {isPublic ? '🌐 PUBLIC' : '🔒 PRIVATE'}
  </span>
);

const Placeholder: React.FC<{ size: number; p: Palette }> = ({ size, p }) => (
  <div
    aria-hidden
    style={{
      width: `${size}px`,
      height: `${size}px`,
      borderRadius: '12px',
      flexShrink: 0,
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      fontSize: `${Math.round(size / 2.2)}px`,
      backgroundColor: p.surfaceAlt,
      border: `1px solid ${p.border}`,
    }}
  >
    🖼️
  </div>
);

// ---------------------------------------------------------------- component

export const ImageUpload: React.FC<ImageUploadProps> = ({ onAnalysisComplete, theme = 'dark' }) => {
  const isDark = theme === 'dark';
  const p = isDark ? DARK : LIGHT;

  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [previewUrls, setPreviewUrls] = useState<string[]>([]);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [fileError, setFileError] = useState<string | null>(null);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [analysisResults, setAnalysisResults] = useState<any[]>([]);
  const [modalStack, setModalStack] = useState<ModalItem[]>([]);

  // How the last analysis was run. Results keep this even if the checkboxes change afterwards.
  const [lastRun, setLastRun] = useState<{ saved: boolean } | null>(null);

  // Opt-in saving: nothing is stored unless the user is signed in, asks for it, and consents
  const [saveToAccount, setSaveToAccount] = useState<boolean>(false);
  const [consentGiven, setConsentGiven] = useState<boolean>(false);
  const isLoggedIn = Object.keys(getAuthHeaders()).length > 0;
  const canSave = isLoggedIn && saveToAccount && consentGiven;

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const bboxCanvasRef = useRef<HTMLCanvasElement | null>(null);
  // Keeps the current object URLs so they can be released on change and on unmount
  const previewUrlsRef = useRef<string[]>([]);

  const replacePreviews = (urls: string[]) => {
    previewUrlsRef.current.forEach((u) => URL.revokeObjectURL(u));
    previewUrlsRef.current = urls;
    setPreviewUrls(urls);
  };

  useEffect(() => {
    return () => previewUrlsRef.current.forEach((u) => URL.revokeObjectURL(u));
  }, []);

  const currentModal = modalStack.length > 0 ? modalStack[modalStack.length - 1] : null;

  // Escape: go back one level in the modal, or close it
  useEffect(() => {
    if (!currentModal) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setModalStack((prev) => (prev.length > 1 ? prev.slice(0, -1) : []));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [currentModal]);

  // ------------------------------------------------------------ file selection

  const resetResults = () => {
    setAnalysisResults([]);
    setLastRun(null);
    setModalStack([]);
  };

  const selectImages = (rawFiles: File[]) => {
    if (!rawFiles || rawFiles.length === 0) return;

    const validFiles: File[] = [];
    const errors: string[] = [];

    for (const file of rawFiles) {
      if (!isAllowedImageFile(file)) {
        errors.push(`"${file.name}": unsupported format (use JPG, PNG or WebP).`);
        continue;
      }
      if (file.size > MAX_IMAGE_SIZE_BYTES) {
        errors.push(`"${file.name}": exceeds ${formatFileSize(MAX_IMAGE_SIZE_BYTES)} limit.`);
        continue;
      }
      validFiles.push(file);
    }

    if (validFiles.length === 0) {
      setFileError(errors[0] || 'Please choose valid JPG, PNG or WebP images.');
      return;
    }

    setFileError(errors.length > 0 ? errors.join(' ') : null);
    setUploadError(null);
    setSelectedFiles(validFiles);
    replacePreviews(validFiles.map((file) => URL.createObjectURL(file)));
    resetResults();
  };

  const clearImages = () => {
    replacePreviews([]);
    setSelectedFiles([]);
    resetResults();
    setFileError(null);
    setUploadError(null);
  };

  const openFileDialog = () => {
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
      fileInputRef.current.click();
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) selectImages(Array.from(e.target.files));
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      selectImages(Array.from(e.dataTransfer.files));
    }
  };

  // ------------------------------------------------------------ analysis

  const handleUpload = async () => {
    if (selectedFiles.length === 0 || isUploading) return;
    if (saveToAccount && !consentGiven) return;

    setIsUploading(true);
    setUploadError(null);

    const formData = new FormData();
    selectedFiles.forEach((file) => formData.append('files', file));
    // Storage is opt-in: the backend stores a photo only if both flags are true
    formData.append('save_photo', String(canSave));
    formData.append('consent_given', String(canSave));
    formData.append('is_public', 'false');

    try {
      const response = await fetch(`${API_BASE_URL}/batch-images`, {
        method: 'POST',
        headers: getAuthHeaders(),
        body: formData,
      });
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        setUploadError(data.detail || 'Analysis failed. Please check your connection and try again.');
        return;
      }

      setAnalysisResults(data.results || []);
      setLastRun({ saved: canSave });
      onAnalysisComplete?.(data);
    } catch (err) {
      console.error('Failed to process images:', err);
      setUploadError('Could not reach the server.');
    } finally {
      setIsUploading(false);
    }
  };

  // ------------------------------------------------------------ visibility

  const handleToggleVisibility = async (result: any) => {
    const recordId = result.record_id;
    if (recordId == null) return;
    const makePublic = !result.is_public;

    if (makePublic) {
      const ok = window.confirm(
        'Make this photo public?\n\n' +
          'Other users will be able to find it in "similar profiles" and view it. ' +
          'Your name and account details are not shown.\n\n' +
          'Publish only photos of yourself or of people who agreed to it. ' +
          'You can make the photo private or delete it at any time.'
      );
      if (!ok) return;
    }

    try {
      const response = await fetch(`${API_BASE_URL}/photos/${recordId}/visibility`, {
        method: 'PATCH',
        headers: { ...getAuthHeaders(), 'Content-Type': 'application/json' },
        body: JSON.stringify({ is_public: makePublic }),
      });
      if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        window.alert(err.detail || 'Could not change the photo visibility.');
        return;
      }
      const apply = (r: any) => (r.record_id === recordId ? { ...r, is_public: makePublic } : r);
      setAnalysisResults((prev) => prev.map(apply));
      setModalStack((prev) => prev.map((m) => ({ ...m, result: apply(m.result) })));
    } catch (err) {
      console.error('Failed to change visibility:', err);
      window.alert('Could not reach the server.');
    }
  };

  // ------------------------------------------------------------ modal

  const openModal = (item: ModalItem) => setModalStack([item]);
  const pushModal = (item: ModalItem) => setModalStack((prev) => [...prev, item]);
  const popModal = () => setModalStack((prev) => prev.slice(0, -1));
  const closeModal = () => setModalStack([]);

  /** Draws the face bounding box and the emotion label over the analyzed image. */
  const drawBoundingBox = (img: HTMLImageElement, result: any) => {
    const canvas = bboxCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = img.clientWidth;
    const h = img.clientHeight;
    canvas.width = w;
    canvas.height = h;
    ctx.clearRect(0, 0, w, h);

    const bbox = result.bounding_box;
    if (!bbox || bbox.length < 4 || !img.naturalWidth || !img.naturalHeight) return;

    const scaleX = w / img.naturalWidth;
    const scaleY = h / img.naturalHeight;
    const [x, y, bw, bh] = bbox;
    const sx = x * scaleX;
    const sy = y * scaleY;

    ctx.strokeStyle = p.accent;
    ctx.lineWidth = 3;
    ctx.strokeRect(sx, sy, bw * scaleX, bh * scaleY);

    const label = String(result.dominant_emotion || '').toUpperCase();
    ctx.font = 'bold 12px Inter, sans-serif';
    const textWidth = ctx.measureText(label).width;
    const labelY = sy - 22 > 0 ? sy - 22 : sy;
    ctx.fillStyle = p.accent;
    ctx.fillRect(sx, labelY, textWidth + 10, 20);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(label, sx + 5, labelY + 14);
  };

  // ------------------------------------------------------------ derived values

  const totalBytes = selectedFiles.reduce((acc, f) => acc + f.size, 0);
  const summaryTitle =
    selectedFiles.length === 1 ? selectedFiles[0].name : `${selectedFiles.length} photos selected`;
  const summaryMeta =
    selectedFiles.length === 1
      ? formatFileSize(selectedFiles[0].size) +
        '  ·  ' +
        selectedFiles[0].name.slice(selectedFiles[0].name.lastIndexOf('.') + 1).toUpperCase()
      : formatFileSize(totalBytes) +
        '  ·  ' +
        selectedFiles.slice(0, 3).map((f) => f.name).join(', ') +
        (selectedFiles.length > 3 ? '…' : '');

  const savedCount = analysisResults.filter((r) => r.record_id != null).length;
  // Storage options changed after the last analysis: results are still valid, but a new run would differ
  const settingsChanged = lastRun !== null && lastRun.saved !== canSave;
  const primaryDisabled = isUploading || selectedFiles.length === 0 || (saveToAccount && !consentGiven);

  const cssVars = {
    '--iu-accent': p.accent,
    '--iu-accent-soft': isDark ? 'rgba(168, 85, 247, 0.35)' : 'rgba(178, 121, 167, 0.35)',
    '--iu-glow': isDark ? 'rgba(168, 85, 247, 0.25)' : 'rgba(178, 121, 167, 0.15)',
    '--iu-hover': isDark ? 'rgba(168, 85, 247, 0.10)' : '#f4ece8',
  } as unknown as React.CSSProperties;

  // ------------------------------------------------------------ render

  return (
    <div
      style={{
        ...cssVars,
        backgroundColor: isDark ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.85)',
        backdropFilter: 'blur(20px)',
        borderRadius: '24px',
        padding: '28px',
        boxSizing: 'border-box',
        boxShadow: isDark
          ? '0 25px 50px rgba(0, 0, 0, 0.6), 0 0 30px rgba(168, 85, 247, 0.08), inset 0 1px 0 rgba(255,255,255,0.08)'
          : '0 20px 40px rgba(180, 160, 150, 0.12)',
        border: isDark ? '1px solid rgba(168, 85, 247, 0.25)' : '1px solid rgba(255, 255, 255, 0.9)',
        transition: 'all 0.4s ease',
      }}
    >
      <style>{CSS}</style>

      <h3 style={{ margin: '0 0 6px 0', color: p.text, fontSize: '20px', fontWeight: 800 }}>
        Photo Analysis 📸
      </h3>
      <p style={{ margin: '0 0 20px 0', fontSize: '13px', color: p.muted, fontWeight: 500, lineHeight: 1.5 }}>
        Analyze one or several photos. Saving to your account is optional and needs your consent.
        Saved photos are private by default; you can make any of them public later.
      </p>

      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
        onChange={handleFileChange}
        style={{ display: 'none' }}
      />

      {/* Drop zone or selected batch summary */}
      {selectedFiles.length === 0 ? (
        <div
          role="button"
          tabIndex={0}
          className="iu-drop"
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
            marginBottom: '20px',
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
            {isDragging ? 'Drop the photos here' : 'Drag & drop photos here'}
          </div>
          <div style={{ fontSize: '13px', color: p.muted }}>
            or <span style={{ color: p.accentText, fontWeight: 700, textDecoration: 'underline' }}>browse files</span>
          </div>
          <div style={{ fontSize: '12px', color: p.subtle }}>
            JPG, PNG or WebP, up to {formatFileSize(MAX_IMAGE_SIZE_BYTES)} each
          </div>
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
            marginBottom: '16px',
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
            <ImageIcon color={p.accentText} size={22} />
          </div>

          <div style={{ flex: 1, minWidth: 0 }}>
            <div
              title={summaryTitle}
              style={{
                fontSize: '14px',
                fontWeight: 700,
                color: p.text,
                whiteSpace: 'nowrap',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
              }}
            >
              {summaryTitle}
            </div>
            <div
              style={{
                fontSize: '12px',
                color: p.muted,
                marginTop: '3px',
                whiteSpace: 'nowrap',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
              }}
            >
              {summaryMeta}
            </div>
          </div>

          <button
            type="button"
            className="iu-btn"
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
            className="iu-btn"
            onClick={clearImages}
            aria-label="Remove photos"
            title="Remove photos"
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
        <div role="alert" style={{ fontSize: '13px', color: p.danger, fontWeight: 600, marginBottom: '16px' }}>
          {fileError}
        </div>
      )}

      {/* Preview grid: shown before analysis only; results have their own thumbnails */}
      {previewUrls.length > 0 && analysisResults.length === 0 && (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(96px, 1fr))',
            gap: '12px',
            marginBottom: '20px',
          }}
        >
          {previewUrls.map((url, idx) => (
            <img
              key={url}
              src={url}
              alt={selectedFiles[idx]?.name || `preview ${idx + 1}`}
              title={selectedFiles[idx]?.name}
              style={{
                width: '96px',
                height: '96px',
                objectFit: 'cover',
                borderRadius: '12px',
                border: `1px solid ${p.border}`,
                boxShadow: '0 4px 12px rgba(0,0,0,0.1)',
              }}
            />
          ))}
        </div>
      )}

      {/* Storage options */}
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '12px',
          padding: '16px',
          marginBottom: '18px',
          borderRadius: '16px',
          border: `1px solid ${p.border}`,
          backgroundColor: p.surface,
        }}
      >
        <label
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
            fontSize: '13px',
            fontWeight: 700,
            color: p.text,
            cursor: isLoggedIn ? 'pointer' : 'not-allowed',
            opacity: isLoggedIn ? 1 : 0.6,
          }}
        >
          <input
            type="checkbox"
            checked={saveToAccount}
            disabled={!isLoggedIn}
            onChange={(e) => {
              setSaveToAccount(e.target.checked);
              if (!e.target.checked) setConsentGiven(false);
            }}
            style={{ width: '16px', height: '16px', accentColor: p.accent }}
          />
          Save these photos to my account
        </label>

        {!isLoggedIn && (
          <span style={{ fontSize: '12px', color: p.muted }}>
            Sign in to save photos. Without saving, photos are only analyzed.
          </span>
        )}

        {isLoggedIn && !saveToAccount && (
          <span style={{ fontSize: '12px', color: p.muted }}>Photos will be analyzed and not stored.</span>
        )}

        {isLoggedIn && saveToAccount && (
          <label
            style={{
              display: 'flex',
              alignItems: 'flex-start',
              gap: '10px',
              fontSize: '12px',
              lineHeight: 1.55,
              color: p.muted,
              cursor: 'pointer',
            }}
          >
            <input
              type="checkbox"
              checked={consentGiven}
              onChange={(e) => setConsentGiven(e.target.checked)}
              style={{ marginTop: '2px', width: '16px', height: '16px', accentColor: p.accent, flexShrink: 0 }}
            />
            <span>{CONSENT_TEXT}</span>
          </label>
        )}
      </div>

      <button
        type="button"
        className="iu-btn"
        onClick={handleUpload}
        disabled={primaryDisabled}
        style={{
          width: '100%',
          height: '52px',
          padding: '0 20px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          gap: '10px',
          backgroundColor: isUploading ? (isDark ? 'rgba(255,255,255,0.05)' : '#e0d6d1') : p.accent,
          color: isUploading ? p.muted : '#FFFFFF',
          border: 'none',
          borderRadius: '14px',
          fontWeight: 800,
          fontSize: '15px',
          letterSpacing: '0.02em',
          cursor: primaryDisabled ? 'not-allowed' : 'pointer',
          opacity: primaryDisabled && !isUploading ? 0.55 : 1,
          boxShadow:
            isDark && !primaryDisabled ? '0 0 20px rgba(168, 85, 247, 0.4)' : '0 8px 20px rgba(178, 121, 167, 0.3)',
          marginBottom: analysisResults.length > 0 || uploadError ? '24px' : '0',
        }}
      >
        {isUploading ? (
          <>
            <span className="iu-spinner" aria-hidden /> Analyzing images…
          </>
        ) : canSave ? (
          'Analyze & save to my account ⚡'
        ) : (
          'Analyze without saving ⚡'
        )}
      </button>

      {uploadError && (
        <p role="alert" style={{ margin: 0, color: p.danger, fontSize: '13px', fontWeight: 600 }}>
          {uploadError}
        </p>
      )}

      {/* Results */}
      {analysisResults.length > 0 && (
        <div style={{ marginTop: '24px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: '12px', flexWrap: 'wrap' }}>
            <h4 style={{ margin: 0, color: p.text, fontSize: '16px', fontWeight: 700 }}>
              Analysis results ({analysisResults.length})
            </h4>
            <span style={{ fontSize: '12px', color: p.muted, fontWeight: 600 }}>
              {lastRun?.saved
                ? `Saved to your account: ${savedCount} of ${analysisResults.length}`
                : 'Analyzed without saving'}
            </span>
          </div>

          {settingsChanged && (
            <div role="status" style={{ fontSize: '12px', color: p.warn, fontWeight: 600 }}>
              Storage settings changed since this analysis. Analyze again to apply them.
            </div>
          )}

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))', gap: '14px' }}>
            {analysisResults.map((res, idx) => {
              const hasError = Boolean(res.error);
              const previewUrl = previewUrls[idx] || '';
              const filename = res.filename || res.image_name || selectedFiles[idx]?.name || `Image #${idx + 1}`;
              const confidencePct = ((res.confidence || 0) * 100).toFixed(1);

              const openThis = () => {
                if (!hasError) openModal({ result: res, previewUrl, editable: true });
              };

              return (
                <div
                  key={idx}
                  role={hasError ? undefined : 'button'}
                  tabIndex={hasError ? undefined : 0}
                  onClick={openThis}
                  onKeyDown={(e) => {
                    if (!hasError && (e.key === 'Enter' || e.key === ' ')) {
                      e.preventDefault();
                      openThis();
                    }
                  }}
                  className={`iu-card${hasError ? ' iu-card-error' : ''}`}
                  style={{
                    backgroundColor: hasError ? p.dangerBg : p.surface,
                    border: `1px solid ${hasError ? p.danger : isDark ? 'rgba(168, 85, 247, 0.2)' : p.border}`,
                    boxShadow: isDark ? '0 4px 20px rgba(0,0,0,0.2)' : 'none',
                  }}
                >
                  <div
                    title={filename}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '8px',
                      fontSize: '12px',
                      fontWeight: 700,
                      color: p.muted,
                      marginBottom: '12px',
                      minWidth: 0,
                    }}
                  >
                    <ImageIcon color={p.muted} />
                    <span style={{ whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>{filename}</span>
                  </div>

                  {hasError ? (
                    <div style={{ color: p.danger, fontSize: '12px', fontWeight: 600 }}>⚠️ {res.error}</div>
                  ) : (
                    <div style={{ display: 'flex', gap: '14px', alignItems: 'flex-start' }}>
                      {previewUrl ? (
                        <img
                          src={previewUrl}
                          alt=""
                          style={{
                            width: '68px',
                            height: '68px',
                            borderRadius: '12px',
                            objectFit: 'cover',
                            flexShrink: 0,
                            border: `1px solid ${p.border}`,
                          }}
                        />
                      ) : (
                        <Placeholder size={68} p={p} />
                      )}

                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div
                          style={{
                            fontSize: '16px',
                            fontWeight: 800,
                            color: p.accentText,
                            textTransform: 'capitalize',
                            marginBottom: '2px',
                          }}
                        >
                          {res.dominant_emotion || 'Unknown'}
                        </div>
                        <div style={{ fontSize: '12px', color: p.muted, marginBottom: '8px' }}>
                          Confidence <strong style={{ color: p.text }}>{confidencePct}%</strong>
                        </div>
                        <div style={{ height: '6px', borderRadius: '3px', backgroundColor: p.track, overflow: 'hidden', marginBottom: '10px' }}>
                          <div
                            style={{
                              width: `${(res.confidence || 0) * 100}%`,
                              height: '100%',
                              backgroundColor: p.accent,
                              transition: 'width 0.4s ease',
                            }}
                          />
                        </div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
                          {res.record_id != null ? (
                            <VisibilityBadge isPublic={res.is_public} p={p} />
                          ) : (
                            <span style={{ fontSize: '10px', fontWeight: 700, color: p.muted }}>NOT SAVED</span>
                          )}
                          <span style={{ fontSize: '11px', color: p.accentText, fontWeight: 700, whiteSpace: 'nowrap' }}>
                            Details →
                          </span>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Detail modal */}
      {currentModal && (
        <div
          className="iu-overlay"
          onClick={closeModal}
          style={{
            position: 'fixed',
            inset: 0,
            backgroundColor: p.overlay,
            backdropFilter: 'blur(10px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '16px',
            zIndex: 1000,
          }}
        >
          <div
            className="iu-modal"
            role="dialog"
            aria-modal="true"
            aria-label="Photo details"
            onClick={(e) => e.stopPropagation()}
            style={{
              backgroundColor: p.modalBg,
              borderRadius: '24px',
              padding: '28px',
              maxWidth: '580px',
              width: '100%',
              maxHeight: '88vh',
              overflowY: 'auto',
              boxSizing: 'border-box',
              boxShadow: isDark
                ? '0 25px 60px rgba(0,0,0,0.8), 0 0 40px rgba(168, 85, 247, 0.15)'
                : '0 20px 40px rgba(0,0,0,0.18)',
              border: `1px solid ${isDark ? 'rgba(168, 85, 247, 0.3)' : '#f0e6e1'}`,
              color: p.text,
            }}
          >
            {/* Header */}
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '18px', gap: '12px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                {modalStack.length > 1 && (
                  <button
                    type="button"
                    className="iu-btn"
                    onClick={popModal}
                    style={{
                      backgroundColor: p.chipBg,
                      border: 'none',
                      borderRadius: '10px',
                      padding: '6px 12px',
                      color: p.accentText,
                      fontSize: '13px',
                      fontWeight: 700,
                      cursor: 'pointer',
                    }}
                  >
                    ← Back
                  </button>
                )}
                <h3 style={{ margin: 0, fontSize: '18px', fontWeight: 800 }}>Detailed analysis</h3>
              </div>
              <button
                type="button"
                onClick={closeModal}
                aria-label="Close"
                style={{ background: 'none', border: 'none', fontSize: '22px', cursor: 'pointer', color: p.muted, lineHeight: 1 }}
              >
                ✕
              </button>
            </div>

            {/* Image with bounding box */}
            {(currentModal.previewUrl || currentModal.serverPhotoId != null) && (
              <div style={{ display: 'flex', justifyContent: 'center', marginBottom: '20px' }}>
                <div style={{ position: 'relative', display: 'inline-block', lineHeight: 0 }}>
                  {currentModal.previewUrl ? (
                    <img
                      src={currentModal.previewUrl}
                      alt="Analyzed face"
                      onLoad={(e) => drawBoundingBox(e.currentTarget, currentModal.result)}
                      style={{
                        display: 'block',
                        maxWidth: '100%',
                        maxHeight: '280px',
                        borderRadius: '16px',
                        objectFit: 'contain',
                        backgroundColor: isDark ? 'rgba(0,0,0,0.3)' : p.surface,
                        border: `1px solid ${p.border}`,
                      }}
                    />
                  ) : (
                    <AuthImage
                      photoId={currentModal.serverPhotoId as number}
                      alt="Stored photo"
                      fallback={<Placeholder size={120} p={p} />}
                      onLoad={(e) => drawBoundingBox(e.currentTarget, currentModal.result)}
                      style={{
                        display: 'block',
                        maxWidth: '100%',
                        maxHeight: '280px',
                        minWidth: '120px',
                        minHeight: '120px',
                        borderRadius: '16px',
                        objectFit: 'contain',
                        backgroundColor: isDark ? 'rgba(0,0,0,0.3)' : p.surface,
                        border: `1px solid ${p.border}`,
                      }}
                    />
                  )}
                  <canvas
                    ref={bboxCanvasRef}
                    style={{ position: 'absolute', top: 0, left: 0, pointerEvents: 'none' }}
                  />
                </div>
              </div>
            )}

            {/* Dominant emotion */}
            <div
              style={{
                backgroundColor: p.surface,
                borderRadius: '16px',
                padding: '18px',
                marginBottom: '16px',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                border: `1px solid ${isDark ? 'rgba(168, 85, 247, 0.2)' : p.border}`,
              }}
            >
              <div>
                <span style={{ fontSize: '12px', color: p.muted, display: 'block', fontWeight: 600, marginBottom: '4px' }}>
                  Dominant emotion
                </span>
                <strong style={{ fontSize: '24px', color: p.accentText, textTransform: 'capitalize', fontWeight: 800 }}>
                  {currentModal.result.dominant_emotion}
                </strong>
              </div>
              <div style={{ textAlign: 'right' }}>
                <span style={{ fontSize: '12px', color: p.muted, display: 'block', fontWeight: 600, marginBottom: '4px' }}>
                  Confidence
                </span>
                <strong style={{ fontSize: '24px', color: p.text, fontWeight: 800 }}>
                  {((currentModal.result.confidence || 0) * 100).toFixed(1)}%
                </strong>
              </div>
            </div>

            {/* Visibility or "not saved" note (batch photos only) */}
            {currentModal.editable && (
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: '12px',
                  flexWrap: 'wrap',
                  padding: '14px 16px',
                  marginBottom: '16px',
                  borderRadius: '14px',
                  backgroundColor: p.surface,
                  border: `1px solid ${p.border}`,
                }}
              >
                {currentModal.result.record_id != null ? (
                  <>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', minWidth: 0 }}>
                      <VisibilityBadge isPublic={currentModal.result.is_public} p={p} />
                      <span style={{ fontSize: '12px', color: p.muted, maxWidth: '300px', lineHeight: 1.4 }}>
                        {currentModal.result.is_public
                          ? 'Other users can find this photo in similar profiles.'
                          : 'Only you can see this photo.'}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="iu-btn"
                      onClick={() => handleToggleVisibility(currentModal.result)}
                      style={{
                        height: '40px',
                        padding: '0 18px',
                        borderRadius: '10px',
                        border: currentModal.result.is_public ? `1px solid ${p.border}` : 'none',
                        backgroundColor: currentModal.result.is_public ? 'transparent' : p.success,
                        color: currentModal.result.is_public ? p.text : '#FFFFFF',
                        fontWeight: 700,
                        fontSize: '13px',
                        cursor: 'pointer',
                      }}
                    >
                      {currentModal.result.is_public ? 'Make private' : 'Make public'}
                    </button>
                  </>
                ) : (
                  <span style={{ fontSize: '12px', color: p.muted, lineHeight: 1.4 }}>
                    This photo was analyzed but not saved. To keep it, enable saving and consent, then analyze again.
                  </span>
                )}
              </div>
            )}

            {/* Valence and arousal (heuristic) */}
            {currentModal.result.valence != null && currentModal.result.arousal != null && (
              <div style={{ marginBottom: '20px' }}>
                <div style={{ fontSize: '12px', color: p.muted, marginBottom: '8px' }}>
                  Cognitive specs <span style={{ color: p.subtle }}>(heuristic)</span>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px' }}>
                  {[
                    { label: 'Valence', value: currentModal.result.valence },
                    { label: 'Arousal', value: currentModal.result.arousal },
                  ].map((m) => (
                    <div
                      key={m.label}
                      style={{ padding: '14px', borderRadius: '14px', backgroundColor: p.surface, border: `1px solid ${p.border}` }}
                    >
                      <div style={{ fontSize: '12px', color: p.muted, marginBottom: '4px' }}>{m.label}</div>
                      <div style={{ fontSize: '18px', fontWeight: 700, color: p.text }}>{Number(m.value).toFixed(2)}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Probabilities, ranked */}
            {currentModal.result.probabilities && (
              <div style={{ marginBottom: '20px' }}>
                <h4 style={{ margin: '0 0 12px 0', fontSize: '15px', fontWeight: 700 }}>All emotion probabilities</h4>
                {Object.entries(currentModal.result.probabilities as Record<string, number>)
                  .sort((a, b) => b[1] - a[1])
                  .map(([emotion, prob]) => {
                    const isDom =
                      emotion.toLowerCase() === String(currentModal.result.dominant_emotion || '').toLowerCase();
                    return (
                      <div key={emotion} style={{ marginBottom: '10px' }}>
                        <div
                          style={{
                            display: 'flex',
                            justifyContent: 'space-between',
                            fontSize: '12px',
                            color: isDom ? p.text : p.muted,
                            fontWeight: isDom ? 700 : 500,
                            marginBottom: '4px',
                          }}
                        >
                          <span style={{ textTransform: 'capitalize' }}>{emotion}</span>
                          <span>{(prob * 100).toFixed(1)}%</span>
                        </div>
                        <div style={{ height: isDom ? '8px' : '6px', borderRadius: '4px', backgroundColor: p.track, overflow: 'hidden' }}>
                          <div
                            style={{
                              width: `${prob * 100}%`,
                              height: '100%',
                              backgroundColor: isDom ? p.accent : isDark ? 'rgba(168,85,247,0.4)' : '#d2b4c8',
                              transition: 'width 0.4s ease',
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
              </div>
            )}

            {/* Similar profiles */}
            {Array.isArray(currentModal.result.similar_faces) && currentModal.result.similar_faces.length > 0 && (
              <div style={{ marginBottom: '24px' }}>
                <h4 style={{ margin: '0 0 10px 0', fontSize: '15px', fontWeight: 700 }}>Similar profiles 🧬</h4>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  {currentModal.result.similar_faces.map((face: any) => {
                    const localIdx = analysisResults.findIndex((r) => r.record_id != null && r.record_id === face.id);
                    const localResult = localIdx !== -1 ? analysisResults[localIdx] : null;
                    const localPreview = localIdx !== -1 ? previewUrls[localIdx] : undefined;
                    const name = face.image_name || `Photo #${face.id}`;

                    const openSimilar = () =>
                      pushModal({
                        result: localResult || {
                          dominant_emotion: face.emotion_label || 'unknown',
                          confidence: face.confidence ?? 0,
                          image_name: name,
                          record_id: face.id,
                          is_public: null,
                          bounding_box: [],
                          similar_faces: [],
                        },
                        previewUrl: localPreview,
                        serverPhotoId: localPreview ? undefined : face.id,
                        editable: Boolean(localResult),
                      });

                    return (
                      <div
                        key={face.id}
                        role="button"
                        tabIndex={0}
                        className="iu-similar"
                        onClick={openSimilar}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            openSimilar();
                          }
                        }}
                        style={{
                          backgroundColor: p.surface,
                          border: `1px solid ${p.border}`,
                          fontSize: '13px',
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: '12px', minWidth: 0 }}>
                          {localPreview ? (
                            <img
                              src={localPreview}
                              alt=""
                              style={{ width: '44px', height: '44px', borderRadius: '10px', objectFit: 'cover', flexShrink: 0 }}
                            />
                          ) : (
                            <AuthImage
                              photoId={face.id}
                              alt=""
                              style={{ width: '44px', height: '44px', borderRadius: '10px', objectFit: 'cover', flexShrink: 0 }}
                              fallback={<Placeholder size={44} p={p} />}
                            />
                          )}
                          <div style={{ minWidth: 0 }}>
                            <span
                              style={{
                                color: p.text,
                                fontWeight: 600,
                                display: 'flex',
                                alignItems: 'center',
                                gap: '8px',
                                whiteSpace: 'nowrap',
                                overflow: 'hidden',
                                textOverflow: 'ellipsis',
                              }}
                            >
                              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{name}</span>
                              {face.is_mine && (
                                <span style={{ fontSize: '10px', color: p.success, fontWeight: 800, flexShrink: 0 }}>YOURS</span>
                              )}
                            </span>
                            {face.emotion_label && (
                              <span style={{ fontSize: '11px', color: p.muted, textTransform: 'capitalize' }}>
                                {face.emotion_label}
                              </span>
                            )}
                          </div>
                        </div>
                        <div style={{ textAlign: 'right', flexShrink: 0 }}>
                          <span style={{ display: 'block', color: p.accentText, fontWeight: 700, fontSize: '12px' }}>
                            Distance {Number(face.distance).toFixed(3)}
                          </span>
                          <span style={{ fontSize: '10px', color: p.muted, fontWeight: 600 }}>Open →</span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            <button
              type="button"
              className="iu-btn"
              onClick={closeModal}
              style={{
                width: '100%',
                padding: '14px',
                backgroundColor: p.accent,
                color: '#FFFFFF',
                border: 'none',
                borderRadius: '14px',
                fontWeight: 700,
                fontSize: '14px',
                cursor: 'pointer',
                boxShadow: isDark ? '0 0 20px rgba(168, 85, 247, 0.4)' : '0 8px 20px rgba(178, 121, 167, 0.3)',
              }}
            >
              Close
            </button>
          </div>
        </div>
      )}
    </div>
  );
};