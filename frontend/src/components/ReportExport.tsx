import React from 'react';
import { EmotionPredictionResponse, AnalyticsFrameData } from '../types/prediction';

interface ReportExportProps {
  currentPrediction: EmotionPredictionResponse | null;
  history: AnalyticsFrameData[];
  theme?: 'light' | 'dark';
}

export const ReportExport: React.FC<ReportExportProps> = ({
  currentPrediction,
  history,
  theme = 'dark',
}) => {
  const isDark = theme === 'dark';

  // Download session analytics as JSON
  const exportToJSON = () => {
    const reportData = {
      export_timestamp: new Date().toISOString(),
      current_prediction: currentPrediction,
      session_history: history,
    };

    const blob = new Blob([JSON.stringify(reportData, null, 2)], {
      type: 'application/json',
    });
    downloadFile(blob, `emotion_analytics_report_${Date.now()}.json`);
  };

  // Download session analytics as CSV
  const exportToCSV = () => {
    if (history.length === 0) {
      alert('No history data available to export.');
      return;
    }

    const headers = [
      'Timestamp',
      'Dominant Emotion',
      'Confidence (%)',
      'Valence',
      'Arousal',
      'Happy',
      'Surprise',
      'Neutral',
      'Sad',
      'Angry',
      'Fear',
      'Disgust',
    ];

    const rows = history.map((item) => [
      item.timestamp,
      item.dominant_emotion,
      (item.confidence * 100).toFixed(2),
      item.valence.toFixed(2),
      item.arousal.toFixed(2),
      (item.probabilities.happy * 100).toFixed(2),
      (item.probabilities.surprise * 100).toFixed(2),
      (item.probabilities.neutral * 100).toFixed(2),
      (item.probabilities.sad * 100).toFixed(2),
      (item.probabilities.angry * 100).toFixed(2),
      (item.probabilities.fear * 100).toFixed(2),
      (item.probabilities.disgust * 100).toFixed(2),
    ]);

    const csvContent =
      'data:text/csv;charset=utf-8,' +
      [headers.join(','), ...rows.map((e) => e.join(','))].join('\n');

    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `emotion_session_report_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Helper function to trigger browser download
  const downloadFile = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: '16px',
        backgroundColor: isDark ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.85)',
        backdropFilter: 'blur(20px)',
        padding: '24px',
        borderRadius: '24px',
        color: isDark ? '#f3f4f6' : '#4a403a',
        boxShadow: isDark 
          ? '0 25px 50px rgba(0, 0, 0, 0.6), 0 0 30px rgba(168, 85, 247, 0.08), inset 0 1px 0 rgba(255,255,255,0.08)' 
          : '0 20px 40px rgba(180, 160, 150, 0.12)',
        border: isDark ? '1px solid rgba(168, 85, 247, 0.25)' : '1px solid rgba(255, 255, 255, 0.9)',
        width: '100%',
        maxWidth: '380px',
        boxSizing: 'border-box',
        transition: 'all 0.4s ease',
      }}
    >
      <div style={{ fontSize: '16px', fontWeight: 800, color: isDark ? '#f3f4f6' : '#4a403a' }}>
        Export Analytics & Reports 📊
      </div>

      <div style={{ display: 'flex', gap: '10px' }}>
        <button
          onClick={exportToJSON}
          disabled={!currentPrediction && history.length === 0}
          style={{
            flex: 1,
            padding: '12px 14px',
            backgroundColor: isDark ? '#3b82f6' : '#1d4ed8',
            color: '#FFFFFF',
            border: 'none',
            borderRadius: '12px',
            cursor: !currentPrediction && history.length === 0 ? 'not-allowed' : 'pointer',
            fontWeight: 700,
            fontSize: '13px',
            opacity: !currentPrediction && history.length === 0 ? 0.4 : 1,
            boxShadow: isDark ? '0 0 15px rgba(59, 130, 246, 0.3)' : '0 4px 12px rgba(29, 78, 216, 0.2)',
            transition: 'all 0.3s ease',
          }}
        >
          Export JSON
        </button>

        <button
          onClick={exportToCSV}
          disabled={history.length === 0}
          style={{
            flex: 1,
            padding: '12px 14px',
            backgroundColor: isDark ? '#10b981' : '#15803d',
            color: '#FFFFFF',
            border: 'none',
            borderRadius: '12px',
            cursor: history.length === 0 ? 'not-allowed' : 'pointer',
            fontWeight: 700,
            fontSize: '13px',
            opacity: history.length === 0 ? 0.4 : 1,
            boxShadow: isDark ? '0 0 15px rgba(16, 185, 129, 0.3)' : '0 4px 12px rgba(21, 128, 61, 0.2)',
            transition: 'all 0.3s ease',
          }}
        >
          Export CSV
        </button>
      </div>
    </div>
  );
};