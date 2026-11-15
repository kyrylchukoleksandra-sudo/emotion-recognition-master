import React, { useEffect, useRef, useState } from 'react';
import { getLandmarks } from '../api/client';
import { LandmarkPoint } from '../types/prediction';

interface LandmarkOverlayProps {
  imageBlob: Blob | null;
  width?: number;
  height?: number;
  theme?: 'light' | 'dark';
}

export const LandmarkOverlay: React.FC<LandmarkOverlayProps> = ({
  imageBlob,
  width = 640,
  height = 480,
  theme = 'dark',
}) => {
  const isDark = theme === 'dark';
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [landmarksCount, setLandmarksCount] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!imageBlob) return;

    const fetchAndDrawLandmarks = async () => {
      setLoading(true);
      setError(null);

      try {
        const response = await getLandmarks(imageBlob);
        setLandmarksCount(response.landmarks_count);

        const canvas = canvasRef.current;
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        canvas.width = width;
        canvas.height = height;
        ctx.clearRect(0, 0, width, height);

        // Колір сітки точок (неоново-блакитний в темній темі, фірмовий в світлій)
        const primaryColor = isDark ? '#38bdf8' : '#b279a7';

        // Draw facial landmark points
        ctx.fillStyle = primaryColor;
        response.landmarks.forEach((point: LandmarkPoint) => {
          ctx.beginPath();
          ctx.arc(point.x, point.y, 2, 0, 2 * Math.PI);
          ctx.fill();
        });

        // Draw bounding box if present
        if (response.bounding_box) {
          const [x, y, w, h] = response.bounding_box;
          ctx.strokeStyle = primaryColor;
          ctx.lineWidth = 2;
          ctx.setLineDash([4, 4]); // Dashed bounding box
          ctx.strokeRect(x, y, w, h);
          ctx.setLineDash([]);
        }
      } catch (err: any) {
        setError(err.message || 'Failed to extract facial landmarks');
      } finally {
        setLoading(false);
      }
    };

    fetchAndDrawLandmarks();
  }, [imageBlob, width, height, isDark]);

  return (
    <div 
      style={{ 
        position: 'relative', 
        width: '100%', 
        maxWidth: `${width}px`, 
        aspectRatio: `${width} / ${height}`,
        backgroundColor: isDark ? 'rgba(0, 0, 0, 0.4)' : '#fcf8f6',
        borderRadius: '16px',
        overflow: 'hidden',
        border: isDark ? '1px solid rgba(255, 255, 255, 0.08)' : '1px solid #ebdcd5',
        boxShadow: isDark ? '0 10px 30px rgba(0,0,0,0.5)' : '0 8px 24px rgba(0,0,0,0.06)',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        boxSizing: 'border-box',
      }}
    >
      <canvas
        ref={canvasRef}
        style={{
          position: 'absolute',
          top: 0,
          left: 0,
          width: '100%',
          height: '100%',
          pointerEvents: 'none',
          objectFit: 'contain',
        }}
      />
      {loading && (
        <div style={{ color: isDark ? '#c084fc' : '#b279a7', fontSize: '13px', fontWeight: 700, zIndex: 2 }}>
          Extracting facial landmarks... 🧬
        </div>
      )}
      {error && <div style={{ color: '#ef4444', fontSize: '13px', fontWeight: 600, zIndex: 2 }}>{error}</div>}
      {landmarksCount > 0 && !loading && (
        <div 
          style={{ 
            position: 'absolute', 
            bottom: '12px', 
            left: '12px', 
            backgroundColor: isDark ? 'rgba(13, 17, 28, 0.8)' : 'rgba(255, 255, 255, 0.85)',
            backdropFilter: 'blur(8px)',
            padding: '6px 12px',
            borderRadius: '10px',
            color: isDark ? '#9ca3af' : '#6e625a', 
            fontSize: '12px', 
            fontWeight: 600,
            border: isDark ? '1px solid rgba(255,255,255,0.08)' : '1px solid #ebdcd5',
            zIndex: 2,
          }}
        >
          Landmarks detected: <strong style={{ color: isDark ? '#38bdf8' : '#b279a7' }}>{landmarksCount} points</strong>
        </div>
      )}
    </div>
  );
};