import React, { useEffect, useRef, useState } from 'react';
import { EmotionPredictionResponse } from '../types/prediction';

// Operational uncertainty threshold (top-1 vs top-2 margin); same value as in WebcamFeed.
const LOW_MARGIN_THRESHOLD = 0.15;

interface LandmarkOverlayProps {
  /** Object URL or data URL of the analyzed photo. */
  imageUrl: string | null;
  /** Result of /predict for this photo. Null before the analysis finishes. */
  prediction: EmotionPredictionResponse | null;
  /** Draw the face bounding box. */
  showBoundingBox?: boolean;
  theme?: 'light' | 'dark';
}

export const LandmarkOverlay: React.FC<LandmarkOverlayProps> = ({
  imageUrl,
  prediction,
  showBoundingBox = true,
  theme = 'dark',
}) => {
  const isDark = theme === 'dark';
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  // Natural pixel size of the photo: the canvas uses the same pixel grid as the bounding box
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number } | null>(null);

  const landmarks = prediction?.landmarks ?? null;
  const hasLandmarks = !!landmarks && landmarks.length > 0;
  const geometryMissing = !!prediction && prediction.geometry_available === false;
  const isUncertain =
    !!prediction && typeof prediction.margin === 'number' && prediction.margin < LOW_MARGIN_THRESHOLD;

  // Redraw whenever the photo, the prediction, or the theme changes
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !naturalSize) return;

    canvas.width = naturalSize.w;
    canvas.height = naturalSize.h;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!prediction) return;

    const [x, y, w, h] = prediction.bounding_box;
    const primary = isDark ? '#38bdf8' : '#b279a7';
    const boxColor = geometryMissing ? '#f59e0b' : isDark ? '#4ade80' : '#22c55e';
    const lineWidth = Math.max(2, canvas.width / 300);

    // 1. Bounding box (dashed when the model ran without geometry)
    if (showBoundingBox) {
      ctx.strokeStyle = boxColor;
      ctx.lineWidth = lineWidth;
      if (geometryMissing) ctx.setLineDash([10, 6]);
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);
    }

    // 2. Landmark points. Coordinates are normalized to the bounding box (same as WebcamFeed).
    if (hasLandmarks && landmarks) {
      const radius = Math.max(1.5, canvas.width / 300);
      ctx.fillStyle = primary;
      landmarks.forEach((pt) => {
        ctx.beginPath();
        ctx.arc(x + pt[0] * w, y + pt[1] * h, radius, 0, 2 * Math.PI);
        ctx.fill();
      });
    }

    // 3. Emotion label above the box
    const label =
      `${prediction.dominant_emotion.toUpperCase()} ${(prediction.confidence * 100).toFixed(0)}%` +
      (isUncertain ? ' ?' : '');
    const fontSize = Math.max(14, canvas.width / 45);
    ctx.font = `bold ${fontSize}px Inter, sans-serif`;
    const textWidth = ctx.measureText(label).width;
    const textHeight = fontSize + 10;
    const boxY = y - textHeight > 0 ? y - textHeight : y;

    ctx.fillStyle = isDark ? 'rgba(74, 222, 128, 0.85)' : 'rgba(34, 197, 94, 0.9)';
    ctx.fillRect(x, boxY, textWidth + 14, textHeight);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(label, x + 7, boxY + fontSize);
  }, [prediction, naturalSize, isDark, showBoundingBox, hasLandmarks, landmarks, geometryMissing, isUncertain]);

  // Reset the size when the photo changes, so the old canvas is not reused
  useEffect(() => {
    setNaturalSize(null);
  }, [imageUrl]);

  const panelStyle: React.CSSProperties = {
    position: 'relative',
    width: '100%',
    backgroundColor: isDark ? 'rgba(0, 0, 0, 0.4)' : '#fcf8f6',
    borderRadius: '16px',
    overflow: 'hidden',
    border: isDark ? '1px solid rgba(255, 255, 255, 0.08)' : '1px solid #ebdcd5',
    boxShadow: isDark ? '0 10px 30px rgba(0,0,0,0.5)' : '0 8px 24px rgba(0,0,0,0.06)',
    boxSizing: 'border-box',
  };

  return (
    <div style={panelStyle}>
      {imageUrl ? (
        <>
          <img
            src={imageUrl}
            alt="Analyzed face"
            onLoad={(e) =>
              setNaturalSize({
                w: e.currentTarget.naturalWidth,
                h: e.currentTarget.naturalHeight,
              })
            }
            style={{ display: 'block', width: '100%', height: 'auto' }}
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
        </>
      ) : (
        <div
          style={{
            minHeight: '240px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: isDark ? '#9ca3af' : '#888888',
            fontSize: '14px',
            fontWeight: 600,
          }}
        >
          No photo selected
        </div>
      )}

      {/* Status badges */}
      {prediction && (
        <div
          style={{
            position: 'absolute',
            bottom: '12px',
            left: '12px',
            display: 'flex',
            flexDirection: 'column',
            gap: '6px',
            zIndex: 2,
          }}
        >
          <span
            style={{
              backgroundColor: isDark ? 'rgba(13, 17, 28, 0.85)' : 'rgba(255, 255, 255, 0.9)',
              padding: '6px 12px',
              borderRadius: '10px',
              color: isDark ? '#9ca3af' : '#6e625a',
              fontSize: '12px',
              fontWeight: 600,
              border: isDark ? '1px solid rgba(255,255,255,0.08)' : '1px solid #ebdcd5',
            }}
          >
            {hasLandmarks ? (
              <>
                Landmarks: <strong style={{ color: isDark ? '#38bdf8' : '#b279a7' }}>{landmarks?.length} points</strong>
              </>
            ) : (
              'No facial landmarks detected'
            )}
          </span>
          {geometryMissing && (
            <span style={{ color: '#f59e0b', fontSize: '12px', fontWeight: 700 }}>
              ⚠ Model ran on the visual head only
            </span>
          )}
          {isUncertain && (
            <span style={{ color: '#f59e0b', fontSize: '12px', fontWeight: 700 }}>
              ? Uncertain: close to a second emotion
            </span>
          )}
        </div>
      )}
    </div>
  );
};