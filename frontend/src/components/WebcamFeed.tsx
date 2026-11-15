import React, { useEffect, useState } from 'react';
import { useCamera } from '../hooks/useCamera';

interface WebcamFeedProps {
  onPredictionUpdate?: (prediction: any) => void;
  isPublicConsent: boolean;
  theme?: 'light' | 'dark';
}

// Точні індекси зовнішнього та внутрішнього контурів губ у MediaPipe Face Mesh
const MOUTH_INDICES = [
  // Зовнішній контур губ
  61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
  185, 40, 39, 37, 0, 267, 269, 270, 409,
  // Внутрішній контур губ
  78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
  191, 80, 81, 82, 13, 312, 311, 310, 415
];

const LEFT_BROW_INDICES = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
const RIGHT_BROW_INDICES = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276];

export const WebcamFeed: React.FC<WebcamFeedProps> = ({ onPredictionUpdate, isPublicConsent, theme = 'dark' }) => {
  const isDark = theme === 'dark';
  const [isXaiActive, setIsXaiActive] = useState<boolean>(false);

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
  } = useCamera(300);

  // Передаємо передбачення батьківському компоненту
  useEffect(() => {
    if (onPredictionUpdate) {
      onPredictionUpdate(prediction);
    }
  }, [prediction, onPredictionUpdate]);

  // Малювання рамки обличчя та динамічних точок XAI на Canvas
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

    // Завжди очищаємо Canvas перед кожним кадром
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Якщо камера вимкнена або немає передбачення — залишаємо Canvas чистим
    if (!isStreaming || !prediction || !prediction.bounding_box) {
      return;
    }

    const [x, y, w, h] = prediction.bounding_box;
    // Дзеркальна X-координата рамки для режиму селфі
    const mirroredX = canvas.width - x - w;

    const confidencePercent = (prediction.confidence * 100).toFixed(0);
    const label = `${prediction.dominant_emotion.toUpperCase()} ${confidencePercent}%`;

    // 1. Рендеринг XAI: Ключові точки обличчя всередині дзеркального Bounding Box
    if (isXaiActive && prediction.landmarks && Array.isArray(prediction.landmarks)) {
      const bs = prediction.blendshapes || {};
      const jawActive = (bs.jawOpen || 0) > 0.25;
      const smileActive = ((bs.mouthSmileLeft || 0) + (bs.mouthSmileRight || 0)) / 2 > 0.2;
      const browActive = ((bs.browInnerUp || 0) + (bs.browOuterUpLeft || 0)) / 2 > 0.2;

      prediction.landmarks.forEach((pt: number[], index: number) => {
        const xNorm = pt[0];
        const yNorm = pt[1];

        // Дзеркальна координата точки по осі X
        const px = canvas.width - (x + xNorm * w);
        const py = y + yNorm * h;

        ctx.beginPath();

        let radius = 1.2;
        let pointColor = isDark ? 'rgba(56, 189, 248, 0.7)' : 'rgba(14, 165, 233, 0.8)';

        if (MOUTH_INDICES.includes(index) && (jawActive || smileActive)) {
          pointColor = '#c084fc'; // Неоновий фіолетовий для губ
          radius = 2.4;
        } else if ((LEFT_BROW_INDICES.includes(index) || RIGHT_BROW_INDICES.includes(index)) && browActive) {
          pointColor = '#fbbf24'; // Золотавий неон для брів
          radius = 2.4;
        }

        ctx.fillStyle = pointColor;
        ctx.arc(px, py, radius, 0, 2 * Math.PI);
        ctx.fill();
      });
    }

    // 2. Рамка навколо обличчя
    ctx.strokeStyle = isDark ? '#4ade80' : '#22c55e';
    ctx.lineWidth = Math.max(3, canvas.width / 200);
    ctx.strokeRect(mirroredX, y, w, h);

    // 3. Фон для тексту основної емоції
    ctx.font = 'bold 15px Inter, sans-serif';
    const textWidth = ctx.measureText(label).width;
    const textHeight = 26;
    const boxY = y - textHeight > 0 ? y - textHeight : y;

    ctx.fillStyle = isDark ? 'rgba(74, 222, 128, 0.85)' : 'rgba(34, 197, 94, 0.9)';
    ctx.fillRect(mirroredX, boxY, textWidth + 14, textHeight);

    // 4. Текст із назвою емоції (залишається невіддзеркаленим для читабельності)
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(label, mirroredX + 7, boxY + 18);
  }, [prediction, videoRef, canvasRef, isDark, isXaiActive, isStreaming]);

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
            transform: 'scaleX(-1)', // Реверс відео як у селфі-камері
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
            Вебкамера вимкнена 📷
          </div>
        )}
      </div>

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
            Увімкнути камеру ⚡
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
                boxShadow: isPaused ? (isDark ? '0 0 15px rgba(74,222,128,0.4)' : 'none') : (isDark ? '0 0 15px rgba(234,179,8,0.4)' : 'none'),
                transition: 'all 0.3s ease',
              }}
            >
              {isPaused ? '▶ Відновити відео' : '⏸ Пауза (зафіксувати емоцію)'}
            </button>

            <button
              onClick={() => setIsXaiActive(!isXaiActive)}
              style={{
                padding: '12px 20px',
                borderRadius: '14px',
                backgroundColor: isXaiActive ? '#0284c7' : (isDark ? '#1e293b' : '#e2e8f0'),
                color: isXaiActive ? '#ffffff' : (isDark ? '#94a3b8' : '#64748b'),
                border: isXaiActive ? '1px solid #38bdf8' : '1px solid transparent',
                cursor: 'pointer',
                fontWeight: 700,
                fontSize: '14px',
                boxShadow: isXaiActive ? '0 0 15px rgba(2, 132, 199, 0.4)' : 'none',
                transition: 'all 0.3s ease',
              }}
            >
              {isXaiActive ? '🔬 XAI Режим: ВКЛ' : '🔬 XAI Режим: ВИМК'}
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
              Вимкнути
            </button>
          </>
        )}
      </div>

      {error && <p style={{ color: '#ef4444', margin: 0, fontSize: '13px', fontWeight: 600 }}>{error}</p>}
    </div>
  );
};