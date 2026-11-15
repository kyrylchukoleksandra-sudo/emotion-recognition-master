import React from 'react';
import { EmotionPredictionResponse, EmotionProbabilities } from '../types/prediction';

interface EmotionPanelProps {
  prediction: EmotionPredictionResponse | null;
  theme?: 'light' | 'dark'; // Отримуємо тему з App.tsx
}

const EMOTION_CONFIG: Record<
  keyof EmotionProbabilities,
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

export const EmotionPanel: React.FC<EmotionPanelProps> = ({ prediction, theme = 'dark' }) => {
  const isDark = theme === 'dark';

  if (!prediction) {
    return (
      <div
        style={{
          width: '100%',
          maxWidth: '380px',
          padding: '32px 24px',
          backgroundColor: isDark ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.85)',
          backdropFilter: 'blur(20px)',
          borderRadius: '24px',
          color: isDark ? '#9ca3af' : '#8c7f78',
          textAlign: 'center',
          boxShadow: isDark 
            ? '0 20px 40px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255,255,255,0.05)' 
            : '0 10px 30px rgba(180, 160, 150, 0.1)',
          border: isDark ? '1px solid rgba(168, 85, 247, 0.2)' : '1px solid rgba(255, 255, 255, 0.9)',
          transition: 'all 0.4s ease',
        }}
      >
        Awaiting webcam stream... ✨
      </div>
    );
  }

  const { dominant_emotion, confidence, probabilities, valence, arousal } = prediction;
  const currentConfig = EMOTION_CONFIG[dominant_emotion] || {
    label: dominant_emotion,
    lightColor: '#8c7f78',
    lightBg: '#f0e6e1',
    darkColor: '#9ca3af',
    darkBg: 'rgba(156, 163, 175, 0.15)',
  };

  const activeColor = isDark ? currentConfig.darkColor : currentConfig.lightColor;
  const activeBg = isDark ? currentConfig.darkBg : currentConfig.lightBg;

  return (
    <div
      style={{
        width: '100%',
        maxWidth: '380px',
        padding: '28px',
        backgroundColor: isDark ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.85)',
        backdropFilter: 'blur(20px)',
        borderRadius: '24px',
        color: isDark ? '#f3f4f6' : '#4a403a',
        boxShadow: isDark 
          ? '0 25px 50px rgba(0, 0, 0, 0.6), 0 0 30px rgba(168, 85, 247, 0.08), inset 0 1px 0 rgba(255,255,255,0.08)' 
          : '0 20px 40px rgba(180, 160, 150, 0.12)',
        border: isDark ? '1px solid rgba(168, 85, 247, 0.25)' : '1px solid rgba(255, 255, 255, 0.9)',
        display: 'flex',
        flexDirection: 'column',
        gap: '20px',
        transition: 'all 0.4s ease',
      }}
    >
      {/* 1. Головна емоція */}
      <div style={{ textAlign: 'center' }}>
        <span style={{ 
          fontSize: '11px', 
          color: isDark ? '#9ca3af' : '#a0938a', 
          textTransform: 'uppercase', 
          letterSpacing: '1.5px', 
          fontWeight: 700 
        }}>
          Dominant Emotion
        </span>
        <div
          style={{
            fontSize: '22px',
            fontWeight: 800,
            color: activeColor,
            marginTop: '8px',
            display: 'inline-block',
            padding: '6px 20px',
            backgroundColor: activeBg,
            borderRadius: '16px',
            border: isDark ? `1px solid ${activeColor}40` : 'none',
            boxShadow: isDark ? `0 0 20px ${activeColor}30` : 'none',
          }}
        >
          {currentConfig.label}
        </div>
        <div style={{ fontSize: '13px', color: isDark ? '#9ca3af' : '#8c7f78', marginTop: '8px', fontWeight: 500 }}>
          Confidence: <strong style={{ color: isDark ? '#f3f4f6' : '#4a403a' }}>{(confidence * 100).toFixed(1)}%</strong>
        </div>
      </div>

      <hr style={{ borderColor: isDark ? 'rgba(255, 255, 255, 0.08)' : '#f5eeea', margin: 0 }} />

      {/* 2. Когнітивні шкали */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
        <div style={{ fontSize: '13px', fontWeight: 700, color: isDark ? '#e5e7eb' : '#6e625a' }}>
          Cognitive Specs
        </div>

        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: isDark ? '#9ca3af' : '#8c7f78' }}>
            <span>Valence</span>
            <span style={{ fontWeight: 600 }}>{valence.toFixed(2)}</span>
          </div>
          <div style={{ width: '100%', height: '8px', backgroundColor: isDark ? 'rgba(255, 255, 255, 0.06)' : '#f7f2ef', borderRadius: '10px', marginTop: '4px', overflow: 'hidden' }}>
            <div
              style={{
                width: `${((valence + 1) / 2) * 100}%`,
                height: '100%',
                backgroundColor: valence >= 0 ? (isDark ? '#4ade80' : '#b5d8b5') : (isDark ? '#f87171' : '#f2b6b1'),
                borderRadius: '10px',
                transition: 'width 0.4s cubic-bezier(0.4, 0, 0.2, 1)',
              }}
            />
          </div>
        </div>

        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: isDark ? '#9ca3af' : '#8c7f78' }}>
            <span>Arousal</span>
            <span style={{ fontWeight: 600 }}>{arousal.toFixed(2)}</span>
          </div>
          <div style={{ width: '100%', height: '8px', backgroundColor: isDark ? 'rgba(255, 255, 255, 0.06)' : '#f7f2ef', borderRadius: '10px', marginTop: '4px', overflow: 'hidden' }}>
            <div
              style={{
                width: `${arousal * 100}%`,
                height: '100%',
                backgroundColor: isDark ? '#38bdf8' : '#fce1cb',
                borderRadius: '10px',
                transition: 'width 0.4s cubic-bezier(0.4, 0, 0.2, 1)',
              }}
            />
          </div>
        </div>
      </div>

      <hr style={{ borderColor: isDark ? 'rgba(255, 255, 255, 0.08)' : '#f5eeea', margin: 0 }} />

      {/* 3. Прогрес-бари 7 емоцій */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
        <div style={{ fontSize: '13px', fontWeight: 700, color: isDark ? '#e5e7eb' : '#6e625a' }}>
          Probabilities
        </div>

        {(Object.keys(probabilities) as Array<keyof EmotionProbabilities>).map((key) => {
          const value = probabilities[key];
          const percent = (value * 100).toFixed(1);
          const config = EMOTION_CONFIG[key];
          const isDominant = key === dominant_emotion;

          return (
            <div key={key}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: '12px',
                  color: isDominant 
                    ? (isDark ? '#f3f4f6' : '#4a403a') 
                    : (isDark ? '#9ca3af' : '#9e9189'),
                  fontWeight: isDominant ? 700 : 500,
                }}
              >
                <span>{config.label}</span>
                <span>{percent}%</span>
              </div>
              <div
                style={{
                  width: '100%',
                  height: '6px',
                  backgroundColor: isDark ? 'rgba(255, 255, 255, 0.06)' : '#f7f2ef',
                  borderRadius: '10px',
                  marginTop: '4px',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    width: `${percent}%`,
                    height: '100%',
                    backgroundColor: isDark ? config.darkColor : config.lightColor,
                    borderRadius: '10px',
                    transition: 'width 0.4s cubic-bezier(0.4, 0, 0.2, 1)',
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};