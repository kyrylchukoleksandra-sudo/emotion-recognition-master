import React, { useState, useEffect } from 'react';

interface ImageUploadProps {
  isPublicConsent: boolean;
  onAnalysisComplete?: (results: any) => void;
  theme?: 'light' | 'dark';
}

export const ImageUpload: React.FC<ImageUploadProps> = ({
  isPublicConsent,
  onAnalysisComplete,
  theme = 'dark',
}) => {
  const isDark = theme === 'dark';

  const [selectedFiles, setSelectedFiles] = useState<FileList | null>(null);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [previewUrls, setPreviewUrls] = useState<string[]>([]);
  const [analysisResults, setAnalysisResults] = useState<any[]>([]);
  const [modalHistory, setModalHistory] = useState<Array<{ result: any; previewUrl?: string }>>([]);

  const currentModalItem = modalHistory.length > 0 ? modalHistory[modalHistory.length - 1] : null;

  useEffect(() => {
    return () => {
      previewUrls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [previewUrls]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      previewUrls.forEach((url) => URL.revokeObjectURL(url));

      setSelectedFiles(e.target.files);
      const urls = Array.from(e.target.files).map((file) =>
        URL.createObjectURL(file)
      );
      setPreviewUrls(urls);
      setAnalysisResults([]);
      setModalHistory([]);
    }
  };

  const handleUpload = async () => {
    if (!selectedFiles || selectedFiles.length === 0) return;

    setIsUploading(true);
    const formData = new FormData();
    Array.from(selectedFiles).forEach((file) => {
      formData.append('files', file);
    });
    formData.append('is_public', String(isPublicConsent));

    try {
      const response = await fetch('http://localhost:8000/api/v1/batch-images', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${localStorage.getItem('token') || ''}`,
        },
        body: formData,
      });

      const data = await response.json();

      if (response.ok) {
        const resultsArray = data.results || [];
        setAnalysisResults(resultsArray);

        if (onAnalysisComplete) {
          onAnalysisComplete(data);
        }
      }
    } catch (err) {
      console.error('Failed to process images:', err);
    } finally {
      setIsUploading(false);
    }
  };

  const handleOpenModal = (result: any, previewUrl?: string) => {
    setModalHistory([{ result, previewUrl }]);
  };

  const handlePushToModal = (result: any, previewUrl?: string) => {
    setModalHistory((prev) => [...prev, { result, previewUrl }]);
  };

  const handlePopModal = () => {
    setModalHistory((prev) => prev.slice(0, prev.length - 1));
  };

  const handleCloseModal = () => {
    setModalHistory([]);
  };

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
        transition: 'all 0.4s ease',
      }}
    >
      <h3 style={{ margin: '0 0 8px 0', color: isDark ? '#f3f4f6' : '#4a403a', fontSize: '20px', fontWeight: 800 }}>
        Batch Image Upload 📸
      </h3>
      <p style={{ margin: '0 0 20px 0', fontSize: '13px', color: isDark ? '#9ca3af' : '#9e8c83', fontWeight: 500 }}>
        Upload single or multiple images for emotion analysis and feature indexing.
      </p>

      {/* Стилізований інпут файлів */}
      <div
        style={{
          border: isDark ? '2px dashed rgba(168, 85, 247, 0.3)' : '2px dashed #d2b4c8',
          borderRadius: '16px',
          padding: '20px',
          textAlign: 'center',
          backgroundColor: isDark ? 'rgba(255, 255, 255, 0.02)' : 'rgba(252, 248, 246, 0.5)',
          marginBottom: '20px',
          transition: 'all 0.3s ease',
        }}
      >
        <input
          type="file"
          multiple
          accept="image/*"
          onChange={handleFileChange}
          style={{
            display: 'block',
            width: '100%',
            fontSize: '13px',
            color: isDark ? '#9ca3af' : '#6e625a',
            cursor: 'pointer',
          }}
        />
      </div>

      {/* Image Preview Grid */}
      {previewUrls.length > 0 && (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(80px, 1fr))',
            gap: '12px',
            marginBottom: '20px',
          }}
        >
          {previewUrls.map((url, idx) => (
            <img
              key={idx}
              src={url}
              alt="preview"
              style={{
                width: '100%',
                height: '80px',
                objectFit: 'cover',
                borderRadius: '12px',
                border: isDark ? '1px solid rgba(255,255,255,0.1)' : '1px solid #e0d6d1',
                boxShadow: '0 4px 12px rgba(0,0,0,0.1)',
              }}
            />
          ))}
        </div>
      )}

      <button
        onClick={handleUpload}
        disabled={isUploading || !selectedFiles}
        style={{
          width: '100%',
          padding: '14px 20px',
          backgroundColor: isUploading 
            ? (isDark ? 'rgba(255,255,255,0.05)' : '#e0d6d1') 
            : (isDark ? '#a855f7' : '#b279a7'),
          color: '#FFFFFF',
          border: 'none',
          borderRadius: '16px',
          fontWeight: 700,
          fontSize: '14px',
          cursor: isUploading ? 'not-allowed' : 'pointer',
          marginBottom: analysisResults.length > 0 ? '24px' : '0',
          boxShadow: isDark && !isUploading ? '0 0 20px rgba(168, 85, 247, 0.4)' : '0 8px 20px rgba(178, 121, 167, 0.3)',
          transition: 'all 0.3s ease',
        }}
      >
        {isUploading ? 'Analyzing Images...' : 'Analyze & Store Features ⚡'}
      </button>

      {/* Results Grid */}
      {analysisResults.length > 0 && (
        <div style={{ marginTop: '24px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <h4 style={{ margin: '0 0 4px 0', color: isDark ? '#f3f4f6' : '#4a403a', fontSize: '16px', fontWeight: 700 }}>
            Analysis Results ({analysisResults.length})
          </h4>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
              gap: '14px',
            }}
          >
            {analysisResults.map((res, idx) => {
              const hasError = Boolean(res.error);
              const previewUrl = previewUrls[idx] || '';
              const filename = res.filename || res.image_name || `Image #${idx + 1}`;

              return (
                <div
                  key={idx}
                  onClick={() => {
                    if (!hasError) {
                      handleOpenModal(res, previewUrl);
                    }
                  }}
                  style={{
                    backgroundColor: hasError 
                      ? (isDark ? 'rgba(239, 68, 68, 0.1)' : '#fff5f5') 
                      : (isDark ? 'rgba(255, 255, 255, 0.03)' : '#fcf8f6'),
                    borderRadius: '16px',
                    padding: '16px',
                    border: hasError 
                      ? (isDark ? '1px solid rgba(239, 68, 68, 0.3)' : '1px solid #fecaca') 
                      : (isDark ? 'rgba(168, 85, 247, 0.2)' : '1px solid #ebdcd5'),
                    cursor: hasError ? 'default' : 'pointer',
                    transition: 'all 0.2s ease',
                    userSelect: 'none',
                    boxShadow: isDark ? '0 4px 20px rgba(0,0,0,0.2)' : 'none',
                  }}
                  onMouseEnter={(e) => {
                    if (!hasError) {
                      e.currentTarget.style.transform = 'translateY(-3px)';
                      e.currentTarget.style.boxShadow = isDark 
                        ? '0 10px 25px rgba(168, 85, 247, 0.25)' 
                        : '0 8px 20px rgba(178, 121, 167, 0.15)';
                    }
                  }}
                  onMouseLeave={(e) => {
                    if (!hasError) {
                      e.currentTarget.style.transform = 'none';
                      e.currentTarget.style.boxShadow = isDark ? '0 4px 20px rgba(0,0,0,0.2)' : 'none';
                    }
                  }}
                >
                  <div
                    style={{
                      fontSize: '12px',
                      fontWeight: 700,
                      color: isDark ? '#9ca3af' : '#8c7f78',
                      marginBottom: '8px',
                      whiteSpace: 'nowrap',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                    }}
                    title={filename}
                  >
                    📄 {filename}
                  </div>

                  {hasError ? (
                    <div style={{ color: '#ef4444', fontSize: '12px' }}>
                      ⚠️ {res.error}
                    </div>
                  ) : (
                    <div>
                      <div
                        style={{
                          fontSize: '15px',
                          fontWeight: 800,
                          color: isDark ? '#c084fc' : '#b279a7',
                          textTransform: 'capitalize',
                          marginBottom: '4px',
                        }}
                      >
                        {res.dominant_emotion || 'Unknown'}
                      </div>
                      <div style={{ fontSize: '12px', color: isDark ? '#9ca3af' : '#a0938a', marginBottom: '8px' }}>
                        Confidence: <strong style={{ color: isDark ? '#f3f4f6' : '#4a403a' }}>{((res.confidence || 0) * 100).toFixed(1)}%</strong>
                      </div>
                      <div
                        style={{
                          width: '100%',
                          height: '6px',
                          backgroundColor: isDark ? 'rgba(255,255,255,0.08)' : '#e5dcd6',
                          borderRadius: '3px',
                          overflow: 'hidden',
                          marginBottom: '8px',
                        }}
                      >
                        <div
                          style={{
                            width: `${(res.confidence || 0) * 100}%`,
                            height: '100%',
                            backgroundColor: isDark ? '#a855f7' : '#b279a7',
                            boxShadow: isDark ? '0 0 10px #a855f7' : 'none',
                          }}
                        />
                      </div>
                      <div style={{ fontSize: '11px', color: isDark ? '#c084fc' : '#b279a7', textAlign: 'right', fontWeight: 700 }}>
                        Click to inspect 🔍
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Detail Modal */}
      {currentModalItem && (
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
          }}
          onClick={handleCloseModal}
        >
          <div
            style={{
              backgroundColor: isDark ? '#0d111c' : '#FFFFFF',
              borderRadius: '28px',
              padding: '32px',
              maxWidth: '580px',
              width: '90%',
              maxHeight: '85vh',
              overflowY: 'auto',
              boxShadow: isDark ? '0 25px 60px rgba(0,0,0,0.8), 0 0 40px rgba(168, 85, 247, 0.15)' : '0 20px 40px rgba(0,0,0,0.18)',
              border: isDark ? '1px solid rgba(168, 85, 247, 0.3)' : '1px solid #f0e6e1',
              color: isDark ? '#f3f4f6' : '#4a403a',
            }}
            onClick={(e) => e.stopPropagation()}
          >
            {/* Header Navigation with Back Button */}
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                {modalHistory.length > 1 && (
                  <button
                    onClick={handlePopModal}
                    style={{
                      backgroundColor: isDark ? 'rgba(255,255,255,0.08)' : '#f4ece8',
                      border: 'none',
                      borderRadius: '10px',
                      padding: '6px 12px',
                      color: isDark ? '#c084fc' : '#b279a7',
                      fontSize: '13px',
                      fontWeight: 700,
                      cursor: 'pointer',
                    }}
                  >
                    ← Back
                  </button>
                )}
                <h3 style={{ margin: 0, color: isDark ? '#f3f4f6' : '#6e625a', fontSize: '18px', fontWeight: 800 }}>
                  Detailed Analysis 📊
                </h3>
              </div>

              <button
                onClick={handleCloseModal}
                style={{
                  background: 'none',
                  border: 'none',
                  fontSize: '22px',
                  cursor: 'pointer',
                  color: isDark ? '#9ca3af' : '#a0938a',
                }}
              >
                ✕
              </button>
            </div>

            {/* Visual Bounding Box Overlay on Image */}
            {currentModalItem.previewUrl && (
              <div style={{ position: 'relative', marginBottom: '20px', display: 'flex', justifyContent: 'center' }}>
                <img
                  id="modal-analyzed-image"
                  src={currentModalItem.previewUrl}
                  alt="Analyzed face"
                  style={{
                    maxWidth: '100%',
                    maxHeight: '260px',
                    borderRadius: '16px',
                    objectFit: 'contain',
                    backgroundColor: isDark ? 'rgba(0,0,0,0.3)' : '#fcf8f6',
                    border: isDark ? '1px solid rgba(255,255,255,0.1)' : '1px solid #ebdcd5',
                  }}
                  onLoad={(e) => {
                    const img = e.currentTarget;
                    const bbox = currentModalItem.result.bounding_box;
                    if (!bbox || bbox.length < 4) return;

                    const canvas = document.getElementById('bbox-canvas') as HTMLCanvasElement;
                    if (!canvas) return;

                    canvas.width = img.clientWidth;
                    canvas.height = img.clientHeight;

                    const ctx = canvas.getContext('2d');
                    if (!ctx) return;

                    const scaleX = img.clientWidth / img.naturalWidth;
                    const scaleY = img.clientHeight / img.naturalHeight;

                    const [x, y, w, h] = bbox;
                    const scaledX = x * scaleX;
                    const scaledY = y * scaleY;
                    const scaledW = w * scaleX;
                    const scaledH = h * scaleY;

                    ctx.clearRect(0, 0, canvas.width, canvas.height);

                    ctx.strokeStyle = isDark ? '#a855f7' : '#b279a7';
                    ctx.lineWidth = 3;
                    ctx.strokeRect(scaledX, scaledY, scaledW, scaledH);

                    const label = `${(currentModalItem.result.dominant_emotion || '').toUpperCase()}`;
                    ctx.font = 'bold 12px Inter, sans-serif';
                    const textWidth = ctx.measureText(label).width;

                    ctx.fillStyle = isDark ? '#a855f7' : '#b279a7';
                    ctx.fillRect(scaledX, scaledY - 22 > 0 ? scaledY - 22 : scaledY, textWidth + 10, 20);

                    ctx.fillStyle = '#FFFFFF';
                    ctx.fillText(label, scaledX + 5, (scaledY - 22 > 0 ? scaledY - 22 : scaledY) + 14);
                  }}
                />

                <canvas
                  id="bbox-canvas"
                  style={{
                    position: 'absolute',
                    top: 0,
                    pointerEvents: 'none',
                  }}
                />
              </div>
            )}

            {/* Dominant Emotion & Confidence Header */}
            <div
              style={{
                backgroundColor: isDark ? 'rgba(255, 255, 255, 0.03)' : '#fcf8f6',
                borderRadius: '16px',
                padding: '18px',
                marginBottom: '16px',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                border: isDark ? '1px solid rgba(168, 85, 247, 0.2)' : '1px solid #ebdcd5',
              }}
            >
              <div>
                <span style={{ fontSize: '12px', color: isDark ? '#9ca3af' : '#a0938a', display: 'block', fontWeight: 500 }}>Dominant Emotion</span>
                <strong style={{ fontSize: '24px', color: isDark ? '#c084fc' : '#b279a7', textTransform: 'capitalize', fontWeight: 800 }}>
                  {currentModalItem.result.dominant_emotion}
                </strong>
              </div>
              <div style={{ textAlign: 'right' }}>
                <span style={{ fontSize: '12px', color: isDark ? '#9ca3af' : '#a0938a', display: 'block', fontWeight: 500 }}>Confidence</span>
                <strong style={{ fontSize: '24px', color: isDark ? '#f3f4f6' : '#6e625a', fontWeight: 800 }}>
                  {((currentModalItem.result.confidence || 0) * 100).toFixed(1)}%
                </strong>
              </div>
            </div>

            {/* Valence & Arousal */}
            {currentModalItem.result.valence !== undefined &&
              currentModalItem.result.valence !== null &&
              currentModalItem.result.arousal !== undefined &&
              currentModalItem.result.arousal !== null && (
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px', marginBottom: '20px' }}>
                  <div style={{ padding: '14px', backgroundColor: isDark ? 'rgba(255, 255, 255, 0.02)' : '#faf6f4', borderRadius: '14px', border: isDark ? '1px solid rgba(255,255,255,0.06)' : '1px solid #f0e6e1' }}>
                    <div style={{ fontSize: '12px', color: isDark ? '#9ca3af' : '#a0938a', marginBottom: '4px' }}>Valence</div>
                    <div style={{ fontSize: '18px', fontWeight: 700, color: isDark ? '#f3f4f6' : '#6e625a' }}>
                      {Number(currentModalItem.result.valence).toFixed(4)}
                    </div>
                  </div>
                  <div style={{ padding: '14px', backgroundColor: isDark ? 'rgba(255, 255, 255, 0.02)' : '#faf6f4', borderRadius: '14px', border: isDark ? '1px solid rgba(255,255,255,0.06)' : '1px solid #f0e6e1' }}>
                    <div style={{ fontSize: '12px', color: isDark ? '#9ca3af' : '#a0938a', marginBottom: '4px' }}>Arousal</div>
                    <div style={{ fontSize: '18px', fontWeight: 700, color: isDark ? '#f3f4f6' : '#6e625a' }}>
                      {Number(currentModalItem.result.arousal).toFixed(4)}
                    </div>
                  </div>
                </div>
              )}

            {/* Emotion Probabilities Distribution */}
            {currentModalItem.result.probabilities && Object.keys(currentModalItem.result.probabilities).length > 0 && (
              <div style={{ marginBottom: '20px' }}>
                <h4 style={{ margin: '0 0 12px 0', fontSize: '15px', color: isDark ? '#f3f4f6' : '#6e625a', fontWeight: 700 }}>
                  All Emotion Probabilities
                </h4>
                {Object.entries(currentModalItem.result.probabilities).map(([emotion, prob]: [string, any]) => (
                  <div key={emotion} style={{ marginBottom: '10px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: isDark ? '#9ca3af' : '#6e625a', marginBottom: '3px', fontWeight: 500 }}>
                      <span style={{ textTransform: 'capitalize' }}>{emotion}</span>
                      <span style={{ fontWeight: 700 }}>{(prob * 100).toFixed(1)}%</span>
                    </div>
                    <div style={{ height: '6px', backgroundColor: isDark ? 'rgba(255,255,255,0.06)' : '#f0e6e1', borderRadius: '3px', overflow: 'hidden' }}>
                      <div
                        style={{
                          width: `${prob * 100}%`,
                          height: '100%',
                          backgroundColor: emotion.toLowerCase() === currentModalItem.result.dominant_emotion?.toLowerCase() ? (isDark ? '#a855f7' : '#b279a7') : (isDark ? 'rgba(168,85,247,0.4)' : '#d2b4c8'),
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* Pgvector Top-K Similar Faces */}
            {currentModalItem.result.similar_faces && currentModalItem.result.similar_faces.length > 0 && (
              <div style={{ marginBottom: '24px' }}>
                <h4 style={{ margin: '0 0 10px 0', fontSize: '15px', color: isDark ? '#f3f4f6' : '#6e625a', fontWeight: 700 }}>
                  pgvector Top Similar Profiles 🧬
                </h4>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  {currentModalItem.result.similar_faces.map((face: any, fIdx: number) => {
                    const targetName = face.image_name || face.filename;
                    const matchedIndex = analysisResults.findIndex(
                      (r) => (r.filename || r.image_name) === targetName
                    );

                    const matchedResult = matchedIndex !== -1 ? analysisResults[matchedIndex] : null;
                    const matchedPreview = matchedIndex !== -1 ? previewUrls[matchedIndex] : currentModalItem.previewUrl;

                    return (
                      <div
                        key={fIdx}
                        onClick={() => {
                          const displayResult = matchedResult || {
                            dominant_emotion: face.emotion_label || 'Unknown',
                            confidence: face.confidence || 1.0,
                            filename: targetName,
                            image_name: targetName,
                            bounding_box: [],
                            similar_faces: [],
                          };

                          handlePushToModal(displayResult, matchedPreview);
                        }}
                        style={{
                          padding: '12px 14px',
                          backgroundColor: isDark ? 'rgba(255, 255, 255, 0.02)' : '#faf6f4',
                          borderRadius: '12px',
                          border: isDark ? '1px solid rgba(255, 255, 255, 0.06)' : '1px solid #ebdcd5',
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          fontSize: '13px',
                          cursor: 'pointer',
                          transition: 'all 0.15s ease',
                          userSelect: 'none',
                        }}
                        onMouseEnter={(e) => {
                          e.currentTarget.style.backgroundColor = isDark ? 'rgba(168, 85, 247, 0.1)' : '#f4ece8';
                          e.currentTarget.style.transform = 'translateX(4px)';
                          e.currentTarget.style.borderColor = isDark ? '#a855f7' : '#b279a7';
                        }}
                        onMouseLeave={(e) => {
                          e.currentTarget.style.backgroundColor = isDark ? 'rgba(255, 255, 255, 0.02)' : '#faf6f4';
                          e.currentTarget.style.transform = 'none';
                          e.currentTarget.style.borderColor = isDark ? 'rgba(255, 255, 255, 0.06)' : '#ebdcd5';
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                          {matchedPreview ? (
                            <img
                              src={matchedPreview}
                              alt="thumb"
                              style={{ width: '28px', height: '28px', borderRadius: '6px', objectFit: 'cover' }}
                            />
                          ) : (
                            <span style={{ fontSize: '16px' }}>🖼️</span>
                          )}
                          <div>
                            <span style={{ color: isDark ? '#f3f4f6' : '#6e625a', fontWeight: '600', display: 'block' }}>
                              {targetName || `Face #${face.id}`}
                            </span>
                            {face.emotion_label && (
                              <span style={{ fontSize: '11px', color: isDark ? '#9ca3af' : '#a0938a', textTransform: 'capitalize' }}>
                                Emotion: {face.emotion_label}
                              </span>
                            )}
                          </div>
                        </div>

                        <div style={{ textAlign: 'right' }}>
                          <span style={{ color: isDark ? '#c084fc' : '#b279a7', fontWeight: 700, display: 'block' }}>
                            Distance: {Number(face.distance).toFixed(4)}
                          </span>
                          <span style={{ fontSize: '10px', color: isDark ? '#c084fc' : '#b279a7', fontWeight: 700 }}>
                            Inspect Match 🔍
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            <button
              onClick={handleCloseModal}
              style={{
                width: '100%',
                padding: '14px',
                backgroundColor: isDark ? '#a855f7' : '#b279a7',
                color: '#FFFFFF',
                border: 'none',
                borderRadius: '14px',
                fontWeight: 700,
                cursor: 'pointer',
                boxShadow: isDark ? '0 0 20px rgba(168, 85, 247, 0.4)' : '0 8px 20px rgba(178, 121, 167, 0.3)',
                transition: 'all 0.3s ease',
              }}
            >
              Close Details
            </button>
          </div>
        </div>
      )}
    </div>
  );
};