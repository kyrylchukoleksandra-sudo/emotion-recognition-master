import React from 'react';
import { EmotionPredictionResponse, EmotionProbabilities } from '../types/prediction';

interface EmotionPanelProps {
  prediction: EmotionPredictionResponse | null;
  theme?: 'light' | 'dark';
}

// Uncertainty threshold on the top-1 vs top-2 margin. Operational value, not validated.
const LOW_MARGIN_THRESHOLD = 0.15;

type EmotionKey = keyof EmotionProbabilities;

const EMOTION_CONFIG: Record<
  EmotionKey,
  { label: string; lightColor: string; lightBg: string; darkColor: string; darkBg: string }
> = {
  happy: { label: 'Happy ✨', lightColor: '#689f76', lightBg: '#d4e7d4', darkColor: '#4ade80', darkBg: 'rgba(74, 222, 128, 0.15)' },
  surprise: { label: 'Surprise 🌸', lightColor: '#b279a7', lightBg: '#e8d7f1', darkColor: '#c084fc', darkBg: 'rgba(192, 132, 252, 0.15)' },
  neutral: { label: 'Neutral ☁️', lightColor: '#8c7f78', lightBg: '#f0e6e1', darkColor: '#9ca3af', darkBg: 'rgba(156, 163, 175, 0.15)' },
  sad: { label: 'Sad 🌧️', lightColor: '#5b8a99', lightBg: '#cce3de', darkColor: '#38bdf8', darkBg: 'rgba(56, 189, 248, 0.15)' },
  angry: { label: 'Angry 🍓', lightColor: '#c96f68', lightBg: '#f7d6d0', darkColor: '#f87171', darkBg: 'rgba(248, 113, 113, 0.15)' },
  fear: { label: 'Fear 🌙', lightColor: '#8a7090', lightBg: '#dfd3e3', darkColor: '#e879f9', darkBg: 'rgba(232, 121, 249, 0.15)' },
  disgust: { label: 'Disgust 🍑', lightColor: '#d18b53', lightBg: '#fce1cb', darkColor: '#fb923c', darkBg: 'rgba(251, 146, 60, 0.15)' },
};

const FALLBACK_CONFIG = {
  label: 'Unknown',
  lightColor: '#8c7f78',
  lightBg: '#f0e6e1',
  darkColor: '#9ca3af',
  darkBg: 'rgba(156, 163, 175, 0.15)',
};

const PANEL_CSS = `
  @keyframes emotionPanelPop {
    from { opacity: 0; transform: scale(0.96); }
    to   { opacity: 1; transform: scale(1); }
  }
  @media (prefers-reduced-motion: reduce) {
    .ep-pop, .ep-fill { animation: none !important; transition: none !important; }
  }
`;

/** Bipolar bar for a value in [-1, 1], filled from the center toward the sign. */
const BipolarBar: React.FC<{
  value: number;
  positive: string;
  negative: string;
  track: string;
}> = ({ value, positive, negative, track }) => {
  const clamped = Math.max(-1, Math.min(1, value));
  const half = Math.abs(clamped) * 50;
  return (
    <div style={{ position: 'relative', width: '100%', height: '8px', borderRadius: '10px', backgroundColor: track }}>
      <div
        style={{
          position: 'absolute',
          left: '50%',
          top: '-2px',
          bottom: '-2px',
          width: '1px',
          backgroundColor: track,
        }}
      />
      <div
        className="ep-fill"
        style={{
          position: 'absolute',
          top: 0,
          height: '100%',
          borderRadius: '10px',
          left: clamped >= 0 ? '50%' : `${50 - half}%`,
          width: `${half}%`,
          backgroundColor: clamped >= 0 ? positive : negative,
          transition: 'all 0.5s cubic-bezier(0.4, 0, 0.2, 1)',
        }}
      />
    </div>
  );
};

/** Thin horizontal bar for a probability in [0, 1]. */
const Bar: React.FC<{ value: number; color: string; track: string; thick?: boolean }> = ({
  value,
  color,
  track,
  thick = false,
}) => (
  <div
    style={{
      width: '100%',
      height: thick ? '8px' : '6px',
      borderRadius: '10px',
      backgroundColor: track,
      overflow: 'hidden',
    }}
  >
    <div
      className="ep-fill"
      style={{
        width: `${Math.max(0, Math.min(1, value)) * 100}%`,
        height: '100%',
        borderRadius: '10px',
        backgroundColor: color,
        transition: 'width 0.5s cubic-bezier(0.4, 0, 0.2, 1)',
      }}
    />
  </div>
);

export const EmotionPanel: React.FC<EmotionPanelProps> = ({ prediction, theme = 'dark' }) => {
  const isDark = theme === 'dark';

  const text = isDark ? '#f3f4f6' : '#4a403a';
  const muted = isDark ? '#9ca3af' : '#8c7f78';
  const subtle = isDark ? '#6b7280' : '#b3a69d';
  const track = isDark ? 'rgba(255, 255, 255, 0.07)' : '#f3ece8';
  const divider = isDark ? 'rgba(255, 255, 255, 0.08)' : '#f1e8e3';

  const panelStyle: React.CSSProperties = {
    width: '100%',
    maxWidth: '380px',
    padding: '28px',
    boxSizing: 'border-box',
    backgroundColor: isDark ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.85)',
    backdropFilter: 'blur(20px)',
    borderRadius: '24px',
    color: text,
    boxShadow: isDark
      ? '0 25px 50px rgba(0, 0, 0, 0.6), 0 0 30px rgba(168, 85, 247, 0.08), inset 0 1px 0 rgba(255,255,255,0.08)'
      : '0 20px 40px rgba(180, 160, 150, 0.12)',
    border: isDark ? '1px solid rgba(168, 85, 247, 0.25)' : '1px solid rgba(255, 255, 255, 0.9)',
    display: 'flex',
    flexDirection: 'column',
    gap: '22px',
    transition: 'all 0.4s ease',
  };

  if (!prediction) {
    return (
      <div
        style={{
          ...panelStyle,
          alignItems: 'center',
          justifyContent: 'center',
          minHeight: '220px',
          textAlign: 'center',
          color: muted,
          fontSize: '14px',
          fontWeight: 600,
        }}
      >
        <style>{PANEL_CSS}</style>
        Awaiting webcam stream… ✨
      </div>
    );
  }

  const { dominant_emotion, confidence, probabilities, valence, arousal } = prediction;
  const config = EMOTION_CONFIG[dominant_emotion] ?? FALLBACK_CONFIG;
  const activeColor = isDark ? config.darkColor : config.lightColor;
  const activeBg = isDark ? config.darkBg : config.lightBg;

  // Ranking of all classes; the second one is used for the "close to" hint
  const ranked = (Object.keys(probabilities) as EmotionKey[]).sort(
    (a, b) => probabilities[b] - probabilities[a]
  );
  const second = ranked[1];
  const uncertain = typeof prediction.margin === 'number' && prediction.margin < LOW_MARGIN_THRESHOLD;

  return (
    <div style={panelStyle}>
      <style>{PANEL_CSS}</style>

      {/* 1. Dominant emotion */}
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '12px' }}>
        <span
          style={{
            fontSize: '11px',
            fontWeight: 700,
            letterSpacing: '0.16em',
            textTransform: 'uppercase',
            color: muted,
          }}
        >
          Dominant emotion
        </span>

        <div
          key={dominant_emotion}
          className="ep-pop"
          style={{
            fontSize: '24px',
            fontWeight: 800,
            color: activeColor,
            padding: '10px 26px',
            borderRadius: '18px',
            backgroundColor: activeBg,
            border: `1px solid ${activeColor}55`,
            boxShadow: `0 0 22px ${activeColor}33`,
            animation: 'emotionPanelPop 0.35s ease',
          }}
        >
          {config.label}
        </div>

        <div style={{ fontSize: '13px', color: muted, fontWeight: 500 }}>
          Confidence <strong style={{ color: text }}>{(confidence * 100).toFixed(1)}%</strong>
        </div>

        {uncertain && second && (
          <div
            style={{
              fontSize: '12px',
              fontWeight: 600,
              color: '#f59e0b',
              backgroundColor: 'rgba(245, 158, 11, 0.1)',
              border: '1px solid rgba(245, 158, 11, 0.3)',
              borderRadius: '999px',
              padding: '4px 12px',
            }}
          >
            Close to {EMOTION_CONFIG[second]?.label ?? second} ({(probabilities[second] * 100).toFixed(1)}%)
          </div>
        )}
      </div>

      <div style={{ height: '1px', backgroundColor: divider }} />

      {/* 2. Cognitive specs (heuristic, not learned) */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <div style={{ display: 'flex', alignItems: 'baseline', gap: '8px' }}>
          <span style={{ fontSize: '13px', fontWeight: 700, color: isDark ? '#e5e7eb' : '#6e625a' }}>
            Cognitive specs
          </span>
          <span style={{ fontSize: '11px', color: subtle }}>heuristic</span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: muted }}>
            <span>Valence</span>
            <span style={{ fontWeight: 700, color: text }}>{valence.toFixed(2)}</span>
          </div>
          <BipolarBar
            value={valence}
            positive={isDark ? '#4ade80' : '#b5d8b5'}
            negative={isDark ? '#f87171' : '#f2b6b1'}
            track={track}
          />
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '10px', color: subtle }}>
            <span>negative</span>
            <span>positive</span>
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: muted }}>
            <span>Arousal</span>
            <span style={{ fontWeight: 700, color: text }}>{arousal.toFixed(2)}</span>
          </div>
          <BipolarBar
            value={arousal}
            positive={isDark ? '#38bdf8' : '#fce1cb'}
            negative={isDark ? '#94a3b8' : '#d6cdc8'}
            track={track}
          />
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '10px', color: subtle }}>
            <span>calm</span>
            <span>activated</span>
          </div>
        </div>
      </div>

      <div style={{ height: '1px', backgroundColor: divider }} />

      {/* 3. Probabilities, ranked */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
        <span style={{ fontSize: '13px', fontWeight: 700, color: isDark ? '#e5e7eb' : '#6e625a' }}>
          Probabilities
        </span>

        {ranked.map((key) => {
          const value = probabilities[key];
          const c = EMOTION_CONFIG[key] ?? FALLBACK_CONFIG;
          const isDominant = key === dominant_emotion;
          return (
            <div key={key} style={{ display: 'flex', flexDirection: 'column', gap: '5px' }}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: '12px',
                  color: isDominant ? text : muted,
                  fontWeight: isDominant ? 700 : 500,
                }}
              >
                <span>{c.label}</span>
                <span>{(value * 100).toFixed(1)}%</span>
              </div>
              <Bar
                value={value}
                color={isDark ? c.darkColor : c.lightColor}
                track={track}
                thick={isDominant}
              />
            </div>
          );
        })}
      </div>
    </div>
  );
};