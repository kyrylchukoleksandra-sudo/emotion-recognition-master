import React, { useEffect, useState } from 'react';
import { useCamera } from '../hooks/useCamera';

interface WebcamFeedProps {
  onPredictionUpdate?: (prediction: any) => void;
  theme?: 'light' | 'dark';
}

type InferenceMode = 'fast' | 'accurate';

// Uncertainty threshold on the top-1 vs top-2 margin. Operational value, not validated:
// tune it on the test set (risk-coverage analysis) and state it in the thesis.
const LOW_MARGIN_THRESHOLD = 0.15;

// Exact indices of the outer and inner lip contours in MediaPipe Face Mesh
const MOUTH_INDICES = [
  // Outer lip contour
  61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
  185, 40, 39, 37, 0, 267, 269, 270, 409,
  // Inner lip contour
  78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
  191, 80, 81, 82, 13, 312, 311, 310, 415,
];

const LEFT_BROW_INDICES = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
const RIGHT_BROW_INDICES = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276];

const MODE_OPTIONS: { value: InferenceMode; label: string; hint: string }[] = [
  { value: 'fast', label: '⚡ Fast', hint: 'Single model: lowest latency' },
  { value: 'accurate', label: '🎯 Accurate', hint: 'Ensemble of 3 models: higher accuracy, slower' },
];

/** Small status chip shown above the video. */
const StatusChip: React.FC<{ color: string; isDark: boolean; children: React.ReactNode }> = ({
  color,
  isDark,
  children,
}) => (
  <span
    style={{
      display: 'inline-flex',
      alignItems: 'center',
      gap: '6px',
      padding: '5px 12px',
      borderRadius: '999px',
      fontSize: '12px',
      fontWeight: 700,
      color,
      backgroundColor: isDark ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.04)',
      border: `1px solid ${color}40`,
    }}
  >
    <span style={{ width: 6, height: 6, borderRadius: '50%', backgroundColor: color }} />
    {children}
  </span>
);

/** Pill switch used for TTA and XAI. */
const ToggleSwitch: React.FC<{
  label: string;
  checked: boolean;
  onChange: () => void;
  accent: string;
  isDark: boolean;
}> = ({ label, checked, onChange, accent, isDark }) => (
  <button
    type="button"
    role="switch"
    aria-checked={checked}
    onClick={onChange}
    style={{
      display: 'inline-flex',
      alignItems: 'center',
      gap: '10px',
      padding: '8px 14px 8px 10px',
      borderRadius: '999px',
      border: `1px solid ${checked ? accent : isDark ? 'rgba(255,255,255,0.1)' : '#e2e8f0'}`,
      backgroundColor: checked ? `${accent}22` : 'transparent',
      color: checked ? accent : isDark ? '#94a3b8' : '#64748b',
      fontWeight: 700,
      fontSize: '13px',
      cursor: 'pointer',
      transition: 'all 0.25s ease',
    }}
  >
    <span
      style={{
        position: 'relative',
        width: 34,
        height: 18,
        borderRadius: 999,
        backgroundColor: checked ? accent : isDark ? '#334155' : '#cbd5e1',
        transition: 'background-color 0.25s ease',
      }}
    >
      <span
        style={{
          position: 'absolute',
          top: 2,
          left: checked ? 18 : 2,
          width: 14,
          height: 14,
          borderRadius: '50%',
          backgroundColor: '#ffffff',
          boxShadow: '0 1px 3px rgba(0,0,0,0.3)',
          transition: 'left 0.25s ease',
        }}
      />
    </span>
    {label}
  </button>
);

/** Segmented control with a sliding indicator for the inference mode. */
const ModeSelector: React.FC<{
  value: InferenceMode;
  onChange: (m: InferenceMode) => void;
  disabled: boolean;
  isDark: boolean;
}> = ({ value, onChange, disabled, isDark }) => {
  const activeHint = MODE_OPTIONS.find((o) => o.value === value)?.hint ?? '';
  const muted = isDark ? '#94a3b8' : '#64748b';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '8px' }}>
      <div
        role="radiogroup"
        aria-label="Inference mode"
        style={{
          position: 'relative',
          display: 'grid',
          gridTemplateColumns: '1fr 1fr',
          width: '320px',
          padding: '4px',
          borderRadius: '14px',
          backgroundColor: isDark ? 'rgba(15, 23, 42, 0.8)' : '#eef2f7',
          border: isDark ? '1px solid rgba(255,255,255,0.08)' : '1px solid #e2e8f0',
          opacity: disabled ? 0.7 : 1,
        }}
      >
        {/* Sliding indicator: moves by its own width, which is exactly half of the track */}
        <div
          aria-hidden
          style={{
            position: 'absolute',
            top: 4,
            bottom: 4,
            left: 4,
            width: 'calc(50% - 4px)',
            borderRadius: '10px',
            background: 'linear-gradient(135deg, #7c3aed, #a855f7)',
            boxShadow: '0 4px 14px rgba(124, 58, 237, 0.35)',
            transform: value === 'accurate' ? 'translateX(100%)' : 'translateX(0)',
            transition: 'transform 0.35s cubic-bezier(0.4, 0, 0.2, 1)',
          }}
        />
        {MODE_OPTIONS.map((opt) => {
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
                padding: '10px 0',
                border: 'none',
                background: 'transparent',
                fontWeight: 700,
                fontSize: '13px',
                color: active ? '#ffffff' : muted,
                cursor: disabled ? 'not-allowed' : 'pointer',
                transition: 'color 0.3s ease',
              }}
            >
              {opt.label}
            </button>
          );
        })}
      </div>
      <span style={{ fontSize: '12px', color: muted }}>
        {disabled ? 'Mode is fixed while the camera is running' : activeHint}
      </span>
    </div>
  );
};

export const WebcamFeed: React.FC<WebcamFeedProps> = ({ onPredictionUpdate, theme = 'dark' }) => {
  const isDark = theme === 'dark';
  const [isXaiActive, setIsXaiActive] = useState<boolean>(false);
  // TTA is off by default; the reported results were obtained without TTA
  const [useTta, setUseTta] = useState<boolean>(false);
  // "fast" = single model (default); "accurate" = ensemble of 3 models (about 3x slower)
  const [inferenceMode, setInferenceMode] = useState<InferenceMode>('fast');

  const {
    videoRef,
    canvasRef,
    isStreaming,
    isPaused,
    prediction,
    error,
    startCamera,
    stopCamera,
    togglePause,
  } = useCamera(300, useTta, inferenceMode);

  // Pass the prediction up to the parent component
  useEffect(() => {
    if (onPredictionUpdate) {
      onPredictionUpdate(prediction);
    }
  }, [prediction, onPredictionUpdate]);

  // Draw the face bounding box, XAI landmark points and the emotion label on the canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !videoRef.current) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const video = videoRef.current;
    const width = video.videoWidth || 640;
    const height = video.videoHeight || 480;

    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    // Always clear the canvas before each frame
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Keep the canvas empty if the camera is off or there is no prediction
    if (!isStreaming || !prediction || !prediction.bounding_box) {
      return;
    }

    // Local constants: TypeScript narrows these reliably
    const [x, y, w, h] = prediction.bounding_box;
    const landmarks = prediction.landmarks;
    const blendshapes = prediction.blendshapes;
    const geometryMissing = prediction.geometry_available === false;
    const uncertain =
      typeof prediction.margin === 'number' && prediction.margin < LOW_MARGIN_THRESHOLD;

    // Mirrored X coordinate of the bounding box for selfie mode
    const mirroredX = canvas.width - x - w;

    const confidencePercent = (prediction.confidence * 100).toFixed(0);
    const label =
      `${prediction.dominant_emotion.toUpperCase()} ${confidencePercent}%` + (uncertain ? ' ?' : '');

    // 1. XAI rendering: face landmarks inside the mirrored bounding box
    if (isXaiActive && landmarks && landmarks.length > 0) {
      const bs = blendshapes || {};
      const jawActive = (bs.jawOpen || 0) > 0.25;
      const smileActive = ((bs.mouthSmileLeft || 0) + (bs.mouthSmileRight || 0)) / 2 > 0.2;
      const browActive = ((bs.browInnerUp || 0) + (bs.browOuterUpLeft || 0)) / 2 > 0.2;

      landmarks.forEach((pt: number[], index: number) => {
        const xNorm = pt[0];
        const yNorm = pt[1];

        // Mirrored X coordinate of the point
        const px = canvas.width - (x + xNorm * w);
        const py = y + yNorm * h;

        ctx.beginPath();

        let radius = 1.2;
        let pointColor = isDark ? 'rgba(56, 189, 248, 0.7)' : 'rgba(14, 165, 233, 0.8)';

        if (MOUTH_INDICES.includes(index) && (jawActive || smileActive)) {
          pointColor = '#c084fc'; // Neon purple for the lips
          radius = 2.4;
        } else if ((LEFT_BROW_INDICES.includes(index) || RIGHT_BROW_INDICES.includes(index)) && browActive) {
          pointColor = '#fbbf24'; // Neon gold for the brows
          radius = 2.4;
        }

        ctx.fillStyle = pointColor;
        ctx.arc(px, py, radius, 0, 2 * Math.PI);
        ctx.fill();
      });
    }

    // 2. Bounding box around the face (dashed amber when the model ran without geometry)
    ctx.strokeStyle = geometryMissing ? '#f59e0b' : isDark ? '#4ade80' : '#22c55e';
    ctx.lineWidth = Math.max(3, canvas.width / 200);
    if (geometryMissing) {
      ctx.setLineDash([10, 6]);
    }
    ctx.strokeRect(mirroredX, y, w, h);
    ctx.setLineDash([]);

    // 3. Background for the emotion label
    ctx.font = 'bold 15px Inter, sans-serif';
    const textWidth = ctx.measureText(label).width;
    const textHeight = 26;
    const boxY = y - textHeight > 0 ? y - textHeight : y;

    ctx.fillStyle = isDark ? 'rgba(74, 222, 128, 0.85)' : 'rgba(34, 197, 94, 0.9)';
    ctx.fillRect(mirroredX, boxY, textWidth + 14, textHeight);

    // 4. Emotion label text (not mirrored, so it stays readable)
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(label, mirroredX + 7, boxY + 18);
  }, [prediction, videoRef, canvasRef, isDark, isXaiActive, isStreaming]);

  const geometryMissing = !!prediction && prediction.geometry_available === false;
  const isUncertain =
    !!prediction && typeof prediction.margin === 'number' && prediction.margin < LOW_MARGIN_THRESHOLD;

  const muted = isDark ? '#94a3b8' : '#64748b';

  return (
    <div
      style={{
        backgroundColor: isDark ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.85)',
        backdropFilter: 'blur(20px)',
        borderRadius: '24px',
        padding: '28px',
        boxShadow: isDark
          ? '0 25px 50px rgba(0, 0, 0, 0.6), 0 0 30px rgba(168, 85, 247, 0.08), inset 0 1px 0 rgba(255,255,255,0.08)'
          : '0 20px 40px rgba(180, 160, 150, 0.12)',
        border: isDark ? '1px solid rgba(168, 85, 247, 0.25)' : '1px solid rgba(255, 255, 255, 0.9)',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        gap: '20px',
        transition: 'all 0.4s ease',
        width: '100%',
        boxSizing: 'border-box',
      }}
    >
      <div
        style={{
          position: 'relative',
          width: '100%',
          maxWidth: '640px',
          aspectRatio: '4 / 3',
          backgroundColor: '#000000',
          borderRadius: '16px',
          overflow: 'hidden',
          boxShadow: isDark ? '0 10px 30px rgba(0,0,0,0.5)' : '0 8px 24px rgba(0,0,0,0.15)',
          border: isDark ? '1px solid rgba(255,255,255,0.1)' : '1px solid #ebdcd5',
          display: 'flex',
          justifyContent: 'center',
          alignItems: 'center',
        }}
      >
        <video
          ref={videoRef}
          style={{
            width: '100%',
            height: '100%',
            objectFit: 'cover',
            display: 'block',
            transform: 'scaleX(-1)', // Mirror the video like a selfie camera
          }}
          playsInline
          muted
        />

        <canvas
          ref={canvasRef}
          style={{
            position: 'absolute',
            top: 0,
            left: 0,
            width: '100%',
            height: '100%',
            pointerEvents: 'none',
          }}
        />

        {!isStreaming && (
          <div
            style={{
              position: 'absolute',
              top: '50%',
              left: '50%',
              transform: 'translate(-50%, -50%)',
              color: isDark ? '#9ca3af' : '#888888',
              fontSize: '16px',
              fontWeight: 600,
            }}
          >
            Webcam is off 📷
          </div>
        )}
      </div>

      {/* Status chips: mode, geometry availability, uncertainty */}
      {isStreaming && prediction && (
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', justifyContent: 'center' }}>
          <StatusChip color={isDark ? '#c4b5fd' : '#7c3aed'} isDark={isDark}>
            {prediction.inference_mode === 'accurate'
              ? `Accurate · ${prediction.n_models ?? 3}-model ensemble`
              : 'Fast · single model'}
          </StatusChip>
          {geometryMissing && (
            <StatusChip color="#f59e0b" isDark={isDark}>
              No facial landmarks · visual model only
            </StatusChip>
          )}
          {isUncertain && (
            <StatusChip color="#f59e0b" isDark={isDark}>
              Uncertain · close to a second emotion
            </StatusChip>
          )}
        </div>
      )}

      <ModeSelector
        value={inferenceMode}
        onChange={setInferenceMode}
        disabled={isStreaming}
        isDark={isDark}
      />

      {/* Options: switches for TTA and XAI */}
      <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', justifyContent: 'center' }}>
        <ToggleSwitch
          label="Test-time augmentation"
          checked={useTta}
          onChange={() => setUseTta(!useTta)}
          accent="#16a34a"
          isDark={isDark}
        />
        <ToggleSwitch
          label="XAI landmarks"
          checked={isXaiActive}
          onChange={() => setIsXaiActive(!isXaiActive)}
          accent="#0284c7"
          isDark={isDark}
        />
      </div>

      {/* Primary actions */}
      <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap', justifyContent: 'center', width: '100%' }}>
        {!isStreaming ? (
          <button
            onClick={startCamera}
            style={{
              padding: '12px 28px',
              borderRadius: '14px',
              backgroundColor: isDark ? '#a855f7' : '#b279a7',
              color: '#FFFFFF',
              border: 'none',
              cursor: 'pointer',
              fontWeight: 700,
              fontSize: '14px',
              boxShadow: isDark ? '0 0 20px rgba(168, 85, 247, 0.4)' : '0 8px 20px rgba(178, 121, 167, 0.3)',
              transition: 'all 0.3s ease',
            }}
          >
            Start camera ⚡
          </button>
        ) : (
          <>
            <button
              onClick={togglePause}
              style={{
                padding: '12px 24px',
                borderRadius: '14px',
                backgroundColor: isPaused ? (isDark ? '#4ade80' : '#28A745') : (isDark ? '#eab308' : '#FFC107'),
                color: '#000000',
                border: 'none',
                cursor: 'pointer',
                fontWeight: 700,
                fontSize: '14px',
                transition: 'all 0.3s ease',
              }}
            >
              {isPaused ? '▶ Resume video' : '⏸ Pause (freeze emotion)'}
            </button>

            <button
              onClick={stopCamera}
              style={{
                padding: '12px 24px',
                borderRadius: '14px',
                backgroundColor: '#ef4444',
                color: '#FFFFFF',
                border: 'none',
                cursor: 'pointer',
                fontWeight: 700,
                fontSize: '14px',
                boxShadow: '0 4px 15px rgba(239, 68, 68, 0.3)',
                transition: 'all 0.3s ease',
              }}
            >
              Stop
            </button>
          </>
        )}
      </div>

      {error && <p style={{ color: '#ef4444', margin: 0, fontSize: '13px', fontWeight: 600 }}>{error}</p>}
    </div>
  );
};