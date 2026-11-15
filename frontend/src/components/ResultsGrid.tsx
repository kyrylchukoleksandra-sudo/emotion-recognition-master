import React from 'react';
import { SearchResultRecord } from '../types/prediction';

interface ResultsGridProps {
  results: SearchResultRecord[];
  loading?: boolean;
  onSelectRecord?: (record: SearchResultRecord) => void;
  theme?: 'light' | 'dark';
}

export const ResultsGrid: React.FC<ResultsGridProps> = ({
  results,
  loading = false,
  onSelectRecord,
  theme = 'dark',
}) => {
  const isDark = theme === 'dark';

  if (loading) {
    return (
      <div
        style={{
          padding: '24px',
          color: isDark ? '#c084fc' : '#b279a7',
          textAlign: 'center',
          backgroundColor: isDark ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.85)',
          backdropFilter: 'blur(20px)',
          borderRadius: '24px',
          border: isDark ? '1px solid rgba(168, 85, 247, 0.2)' : '1px solid rgba(255, 255, 255, 0.9)',
          fontWeight: 700,
          fontSize: '14px',
          boxShadow: isDark ? '0 20px 40px rgba(0, 0, 0, 0.5)' : '0 10px 30px rgba(180, 160, 150, 0.1)',
        }}
      >
        Searching for similar facial expressions in pgvector... 🧬
      </div>
    );
  }

  if (!results || results.length === 0) {
    return (
      <div
        style={{
          padding: '24px',
          color: isDark ? '#9ca3af' : '#8c7f78',
          textAlign: 'center',
          backgroundColor: isDark ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.85)',
          backdropFilter: 'blur(20px)',
          borderRadius: '24px',
          border: isDark ? '1px solid rgba(168, 85, 247, 0.2)' : '1px solid rgba(255, 255, 255, 0.9)',
          fontSize: '14px',
          fontWeight: 500,
          boxShadow: isDark ? '0 20px 40px rgba(0, 0, 0, 0.5)' : '0 10px 30px rgba(180, 160, 150, 0.1)',
        }}
      >
        No similar facial records found.
      </div>
    );
  }

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: '16px',
        backgroundColor: isDark ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.85)',
        backdropFilter: 'blur(20px)',
        padding: '28px',
        borderRadius: '24px',
        width: '100%',
        boxShadow: isDark 
          ? '0 25px 50px rgba(0, 0, 0, 0.6), 0 0 30px rgba(168, 85, 247, 0.08), inset 0 1px 0 rgba(255,255,255,0.08)' 
          : '0 20px 40px rgba(180, 160, 150, 0.12)',
        border: isDark ? '1px solid rgba(168, 85, 247, 0.25)' : '1px solid rgba(255, 255, 255, 0.9)',
        transition: 'all 0.4s ease',
      }}
    >
      <div style={{ fontSize: '18px', fontWeight: 800, color: isDark ? '#f3f4f6' : '#4a403a' }}>
        Similar Faces (pgvector Nearest Neighbors) 🧬
      </div>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fill, minmax(120px, 1fr))',
          gap: '14px',
        }}
      >
        {results.map((item) => {
          const similarityPercent = (item.similarity_score * 100).toFixed(1);

          return (
            <div
              key={item.record_id}
              onClick={() => onSelectRecord && onSelectRecord(item)}
              style={{
                backgroundColor: isDark ? 'rgba(255, 255, 255, 0.03)' : '#fcf8f6',
                borderRadius: '16px',
                padding: '12px',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                cursor: onSelectRecord ? 'pointer' : 'default',
                transition: 'all 0.2s ease',
                border: isDark ? '1px solid rgba(168, 85, 247, 0.2)' : '1px solid #ebdcd5',
                boxShadow: isDark ? '0 4px 15px rgba(0,0,0,0.2)' : 'none',
              }}
              onMouseEnter={(e) => {
                if (onSelectRecord) {
                  e.currentTarget.style.transform = 'translateY(-3px)';
                  e.currentTarget.style.backgroundColor = isDark ? 'rgba(168, 85, 247, 0.1)' : '#f4ece8';
                  e.currentTarget.style.borderColor = isDark ? '#a855f7' : '#b279a7';
                  e.currentTarget.style.boxShadow = isDark ? '0 10px 25px rgba(168, 85, 247, 0.25)' : '0 8px 20px rgba(178, 121, 167, 0.15)';
                }
              }}
              onMouseLeave={(e) => {
                if (onSelectRecord) {
                  e.currentTarget.style.transform = 'none';
                  e.currentTarget.style.backgroundColor = isDark ? 'rgba(255, 255, 255, 0.03)' : '#fcf8f6';
                  e.currentTarget.style.borderColor = isDark ? 'rgba(168, 85, 247, 0.2)' : '1px solid #ebdcd5';
                  e.currentTarget.style.boxShadow = isDark ? '0 4px 15px rgba(0,0,0,0.2)' : 'none';
                }
              }}
            >
              <div
                style={{
                  width: '84px',
                  height: '84px',
                  backgroundColor: isDark ? 'rgba(0,0,0,0.3)' : '#f0e6e1',
                  borderRadius: '12px',
                  overflow: 'hidden',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  marginBottom: '10px',
                  border: isDark ? '1px solid rgba(255,255,255,0.08)' : '1px solid #e0d6d1',
                }}
              >
                {item.image_url ? (
                  <img
                    src={item.image_url}
                    alt={item.image_name}
                    style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                  />
                ) : (
                  <span style={{ fontSize: '26px' }}>👤</span>
                )}
              </div>

              <div
                style={{
                  fontSize: '12px',
                  fontWeight: 800,
                  color: isDark ? '#c084fc' : '#b279a7',
                  textTransform: 'uppercase',
                  textAlign: 'center',
                  marginBottom: '2px',
                }}
              >
                {item.emotion_label}
              </div>

              <div style={{ fontSize: '11px', color: isDark ? '#9ca3af' : '#a0938a', fontWeight: 600 }}>
                Score: {similarityPercent}%
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};