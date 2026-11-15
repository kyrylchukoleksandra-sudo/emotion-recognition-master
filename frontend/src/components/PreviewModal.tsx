import React from 'react';
import { EmotionPredictionResponse, SearchResultRecord } from '../types/prediction';

interface PreviewModalProps {
  isOpen: boolean;
  onClose: () => void;
  prediction?: EmotionPredictionResponse | null;
  selectedRecord?: SearchResultRecord | null;
  theme?: 'light' | 'dark';
}

export const PreviewModal: React.FC<PreviewModalProps> = ({
  isOpen,
  onClose,
  prediction,
  selectedRecord,
  theme = 'dark',
}) => {
  if (!isOpen) return null;

  const isDark = theme === 'dark';

  return (
    <div
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        width: '100vw',
        height: '100vh',
        backgroundColor: 'rgba(0, 0, 0, 0.65)',
        backdropFilter: 'blur(10px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 1000,
        animation: 'fadeIn 0.3s ease',
      }}
      onClick={onClose}
    >
      <div
        style={{
          backgroundColor: isDark ? '#0d111c' : '#FFFFFF',
          borderRadius: '28px',
          padding: '32px',
          width: '520px',
          maxWidth: '90%',
          color: isDark ? '#f3f4f6' : '#4a403a',
          boxShadow: isDark 
            ? '0 25px 60px rgba(0,0,0,0.8), 0 0 40px rgba(168, 85, 247, 0.15)' 
            : '0 20px 40px rgba(0,0,0,0.18)',
          border: isDark ? '1px solid rgba(168, 85, 247, 0.3)' : '1px solid #f0e6e1',
          display: 'flex',
          flexDirection: 'column',
          gap: '20px',
          transition: 'all 0.4s ease',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            borderBottom: isDark ? '1px solid rgba(255, 255, 255, 0.08)' : '1px solid #f0e6e1',
            paddingBottom: '16px',
          }}
        >
          <h3 style={{ margin: 0, fontSize: '20px', fontWeight: 800, color: isDark ? '#f3f4f6' : '#6e625a' }}>
            Frame Inspection Details 🔍
          </h3>
          <button
            onClick={onClose}
            style={{
              background: 'none',
              border: 'none',
              color: isDark ? '#9ca3af' : '#a0938a',
              fontSize: '22px',
              cursor: 'pointer',
              transition: 'color 0.2s ease',
            }}
          >
            ✕
          </button>
        </div>

        {selectedRecord && (
          <div style={{ 
            padding: '16px', 
            borderRadius: '16px', 
            backgroundColor: isDark ? 'rgba(255, 255, 255, 0.03)' : '#fcf8f6',
            border: isDark ? '1px solid rgba(168, 85, 247, 0.2)' : '1px solid #ebdcd5',
            display: 'flex',
            flexDirection: 'column',
            gap: '8px'
          }}>
            <h4 style={{ color: isDark ? '#38bdf8' : '#3b82f6', margin: '0 0 4px 0', fontSize: '15px', fontWeight: 700 }}>
              pgvector Match Record 🧬
            </h4>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px' }}>
              <span style={{ color: isDark ? '#9ca3af' : '#8c7f78' }}>Record ID:</span>
              <strong style={{ color: isDark ? '#f3f4f6' : '#4a403a' }}>{selectedRecord.record_id}</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px' }}>
              <span style={{ color: isDark ? '#9ca3af' : '#8c7f78' }}>Image Name:</span>
              <strong style={{ color: isDark ? '#f3f4f6' : '#4a403a' }}>{selectedRecord.image_name}</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px' }}>
              <span style={{ color: isDark ? '#9ca3af' : '#8c7f78' }}>Emotion Label:</span>
              <strong style={{ color: isDark ? '#c084fc' : '#b279a7', textTransform: 'capitalize' }}>{selectedRecord.emotion_label}</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px' }}>
              <span style={{ color: isDark ? '#9ca3af' : '#8c7f78' }}>Similarity Score:</span>
              <strong style={{ color: isDark ? '#4ade80' : '#15803d' }}>{(selectedRecord.similarity_score * 100).toFixed(2)}%</strong>
            </div>
          </div>
        )}

        {prediction && (
          <div style={{ 
            padding: '16px', 
            borderRadius: '16px', 
            backgroundColor: isDark ? 'rgba(255, 255, 255, 0.03)' : '#fcf8f6',
            border: isDark ? '1px solid rgba(168, 85, 247, 0.2)' : '1px solid #ebdcd5',
            display: 'flex',
            flexDirection: 'column',
            gap: '8px'
          }}>
            <h4 style={{ color: isDark ? '#4ade80' : '#15803d', margin: '0 0 4px 0', fontSize: '15px', fontWeight: 700 }}>
              Current Prediction Specs ⚡
            </h4>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px' }}>
              <span style={{ color: isDark ? '#9ca3af' : '#8c7f78' }}>Dominant Emotion:</span>
              <strong style={{ color: isDark ? '#c084fc' : '#b279a7', textTransform: 'uppercase' }}>{prediction.dominant_emotion}</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px' }}>
              <span style={{ color: isDark ? '#9ca3af' : '#8c7f78' }}>Confidence:</span>
              <strong style={{ color: isDark ? '#f3f4f6' : '#4a403a' }}>{(prediction.confidence * 100).toFixed(2)}%</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px' }}>
              <span style={{ color: isDark ? '#9ca3af' : '#8c7f78' }}>Fused Vector Dimension:</span>
              <strong style={{ color: isDark ? '#f3f4f6' : '#4a403a' }}>{prediction.fused_vector_dim || 512}D</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px' }}>
              <span style={{ color: isDark ? '#9ca3af' : '#8c7f78' }}>Execution Provider:</span>
              <strong style={{ color: isDark ? '#f3f4f6' : '#4a403a' }}>{prediction.execution_provider || 'CPUExecutionProvider'}</strong>
            </div>
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '8px' }}>
          <button
            onClick={onClose}
            style={{
              width: '100%',
              padding: '14px',
              backgroundColor: isDark ? '#a855f7' : '#b279a7',
              color: '#FFFFFF',
              border: 'none',
              borderRadius: '14px',
              cursor: 'pointer',
              fontWeight: 700,
              fontSize: '14px',
              boxShadow: isDark ? '0 0 20px rgba(168, 85, 247, 0.4)' : '0 8px 20px rgba(178, 121, 167, 0.3)',
              transition: 'all 0.3s ease',
            }}
          >
            Close Details
          </button>
        </div>
      </div>
    </div>
  );
};