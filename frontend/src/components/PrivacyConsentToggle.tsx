import React from 'react';

interface PrivacyConsentToggleProps {
  isPublicConsent: boolean;
  setIsPublicConsent: (val: boolean) => void;
  theme?: 'light' | 'dark';
}

export const PrivacyConsentToggle: React.FC<PrivacyConsentToggleProps> = ({
  isPublicConsent,
  setIsPublicConsent,
  theme = 'dark',
}) => {
  const isDark = theme === 'dark';

  return (
    <div
      style={{
        backgroundColor: isDark ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.85)',
        backdropFilter: 'blur(20px)',
        padding: '16px 24px',
        borderRadius: '20px',
        boxShadow: isDark 
          ? '0 20px 40px rgba(0, 0, 0, 0.5), 0 0 25px rgba(168, 85, 247, 0.06)' 
          : '0 10px 30px rgba(180, 160, 150, 0.1)',
        border: isDark 
          ? (isPublicConsent ? '1px solid rgba(168, 85, 247, 0.5)' : '1px solid rgba(168, 85, 247, 0.2)') 
          : (isPublicConsent ? '1px solid #b279a7' : '1px solid rgba(255, 255, 255, 0.9)'),
        marginBottom: '24px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        transition: 'all 0.3s ease',
      }}
    >
      <label
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '14px',
          fontSize: '13px',
          color: isDark ? '#f3f4f6' : '#4a403a',
          cursor: 'pointer',
          fontWeight: 600,
          width: '100%',
        }}
      >
        <input
          type="checkbox"
          checked={isPublicConsent}
          onChange={(e) => setIsPublicConsent(e.target.checked)}
          style={{ 
            accentColor: isDark ? '#a855f7' : '#b279a7', 
            width: '18px', 
            height: '18px',
            cursor: 'pointer' 
          }}
        />
        <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
          <span style={{ fontSize: '14px', fontWeight: 700, color: isDark ? '#f3f4f6' : '#3d322c' }}>
            Public pgvector Feature Indexing 🧬
          </span>
          <span style={{ fontSize: '12px', fontWeight: 400, color: isDark ? '#9ca3af' : '#8c7f78' }}>
            Allow indexing anonymous facial feature embeddings to the shared vector database for similarity search.
          </span>
        </div>
      </label>

      {/* Статус-бейджик */}
      <div
        style={{
          padding: '4px 10px',
          borderRadius: '20px',
          fontSize: '11px',
          fontWeight: 700,
          whiteSpace: 'nowrap',
          backgroundColor: isPublicConsent 
            ? (isDark ? 'rgba(74, 222, 128, 0.15)' : '#d4e7d4') 
            : (isDark ? 'rgba(255, 255, 255, 0.05)' : '#f0e6e1'),
          color: isPublicConsent 
            ? (isDark ? '#4ade80' : '#2e6b3f') 
            : (isDark ? '#9ca3af' : '#8c7f78'),
          border: isPublicConsent 
            ? (isDark ? '1px solid rgba(74, 222, 128, 0.3)' : 'none') 
            : 'none',
        }}
      >
        {isPublicConsent ? 'Public Enabled ✓' : 'Private Mode'}
      </div>
    </div>
  );
};