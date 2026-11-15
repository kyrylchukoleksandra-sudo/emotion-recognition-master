import React, { useRef, useState, useEffect } from 'react';

interface VideoUploadProps {
  isPublicConsent: boolean;
  theme?: 'light' | 'dark';
}

export const VideoUpload: React.FC<VideoUploadProps> = ({
  isPublicConsent,
  theme = 'dark',
}) => {
  const isDark = theme === 'dark';

  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [trackingMode, setTrackingMode] = useState<'multi' | 'single'>('multi');
  const [targetFaceId, setTargetFaceId] = useState<number>(0);
  
  const [isDetecting, setIsDetecting] = useState<boolean>(false);
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [availableFaceIds, setAvailableFaceIds] = useState<number[]>([]);
  const [videoData, setVideoData] = useState<any | null>(null);
  
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [currentTime, setCurrentTime] = useState<number>(0);

  const detectFaces = async (file: File) => {
    setIsDetecting(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch('http://localhost:8000/api/v1/detect-faces', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${localStorage.getItem('token') || ''}`,
        },
        body: formData,
      });

      const data = await response.json();
      if (response.ok && data.available_faces) {
        const ids = data.available_faces.map((f: any) => f.face_id);
        setAvailableFaceIds(ids);
        if (ids.length > 0 && !ids.includes(targetFaceId)) {
          setTargetFaceId(ids[0]);
        }
      }
    } catch (err) {
      console.error('Failed to detect faces:', err);
    } finally {
      setIsDetecting(false);
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      if (videoUrl) {
        URL.revokeObjectURL(videoUrl);
      }
      setVideoFile(file);
      const newUrl = URL.createObjectURL(file);
      setVideoUrl(newUrl);
      setVideoData(null);
      setAvailableFaceIds([]);

      if (trackingMode === 'single') {
        await detectFaces(file);
      }
    }
  };

  const handleModeChange = async (newMode: 'multi' | 'single') => {
    setTrackingMode(newMode);
    if (newMode === 'single' && videoFile && availableFaceIds.length === 0) {
      await detectFaces(videoFile);
    }
  };

  const handleVideoSubmit = async () => {
    if (!videoFile) return;

    setIsProcessing(true);
    const formData = new FormData();
    formData.append('file', videoFile);
    formData.append('mode', trackingMode);
    formData.append('target_face_id', String(targetFaceId));
    formData.append('is_public', String(isPublicConsent));

    try {
      const response = await fetch('http://localhost:8000/api/v1/video', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${localStorage.getItem('token') || ''}`,
        },
        body: formData,
      });

      const data = await response.json();
      if (response.ok) {
        setVideoData(data);
      } else {
        console.error('Server error:', data.detail);
      }
    } catch (err) {
      console.error('Failed to process video emotions:', err);
    } finally {
      setIsProcessing(false);
    }
  };

  const handleExportJSON = () => {
    if (!videoData) return;
    const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(videoData, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute('href', dataStr);
    downloadAnchor.setAttribute('download', `video_analytics_${Date.now()}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  const handleExportCSV = () => {
    if (!videoData || !videoData.timeline) return;

    const headers = ['Timestamp(s)', 'Frame', 'Face ID', 'Dominant Emotion', 'Confidence(%)', 'Valence', 'Arousal'];
    const rows: any[] = [];
    
    videoData.timeline.forEach((item: any) => {
      if (item.faces && Array.isArray(item.faces)) {
        item.faces.forEach((face: any) => {
          rows.push([
            item.timestamp_sec,
            item.frame_number,
            face.face_id,
            face.dominant_emotion,
            (face.confidence * 100).toFixed(1),
            face.valence !== undefined && face.valence !== null ? Number(face.valence).toFixed(4) : '',
            face.arousal !== undefined && face.arousal !== null ? Number(face.arousal).toFixed(4) : '',
          ]);
        });
      }
    });

    const csvContent = 'data:text/csv;charset=utf-8,' + [headers.join(','), ...rows.map((e: any[]) => e.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `video_summary_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    link.remove();
  };

  useEffect(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (video.videoWidth && video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!videoData || !videoData.timeline) return;

    const activeFrame = videoData.timeline.find(
      (item: any) => Math.abs(item.timestamp_sec - currentTime) < 0.5
    );

    if (activeFrame && activeFrame.faces && Array.isArray(activeFrame.faces)) {
      activeFrame.faces.forEach((face: any) => {
        if (face.bounding_box && face.bounding_box.length === 4) {
          const [x, y, w, h] = face.bounding_box;
          const isSelectedTarget = trackingMode === 'single' && face.face_id === targetFaceId;
          
          if (trackingMode === 'single' && !isSelectedTarget) {
            ctx.strokeStyle = isDark ? 'rgba(156, 163, 175, 0.25)' : 'rgba(156, 163, 175, 0.4)';
            ctx.lineWidth = Math.max(2, canvas.width / 300);
          } else {
            ctx.strokeStyle = isSelectedTarget ? (isDark ? '#38bdf8' : '#3b82f6') : (isDark ? '#4ade80' : '#22c55e');
            ctx.lineWidth = Math.max(3, canvas.width / 200);
          }

          ctx.strokeRect(x, y, w, h);

          const confidencePct = face.confidence ? (face.confidence * 100).toFixed(0) : '95';
          const label = `ID:${face.face_id} ${face.dominant_emotion.toUpperCase()} (${confidencePct}%)`;
          
          ctx.font = 'bold 16px Inter, sans-serif';
          const textWidth = ctx.measureText(label).width;

          ctx.fillStyle = ctx.strokeStyle;
          ctx.fillRect(x, y - 30 > 0 ? y - 30 : y, textWidth + 16, 28);

          ctx.fillStyle = '#FFFFFF';
          ctx.fillText(label, x + 8, (y - 30 > 0 ? y - 30 : y) + 20);
        }
      });
    }
  }, [currentTime, videoData, trackingMode, targetFaceId, isDark]);

  const currentActiveFrame = videoData?.timeline?.find(
    (item: any) => Math.abs(item.timestamp_sec - currentTime) < 0.5
  );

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
        display: 'grid',
        gridTemplateColumns: videoData ? '1.4fr 1.1fr' : '1fr',
        gap: '28px',
        transition: 'all 0.4s ease',
      }}
    >
      {/* Left side: player and controls */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        <h3 style={{ margin: 0, color: isDark ? '#f3f4f6' : '#4a403a', fontSize: '20px', fontWeight: 800 }}>
          Interactive Video Emotion Tracker 🎥
        </h3>

        <div
          style={{
            border: isDark ? '2px dashed rgba(168, 85, 247, 0.3)' : '2px dashed #d2b4c8',
            borderRadius: '16px',
            padding: '16px',
            backgroundColor: isDark ? 'rgba(255, 255, 255, 0.02)' : 'rgba(252, 248, 246, 0.5)',
            transition: 'all 0.3s ease',
          }}
        >
          <input
            type="file"
            accept="video/mp4,video/quicktime,video/avi,video/x-m4v"
            onChange={handleFileChange}
            style={{ fontSize: '13px', color: isDark ? '#9ca3af' : '#6e625a', width: '100%', cursor: 'pointer' }}
          />
        </div>

        {isDetecting && (
          <div style={{ fontSize: '13px', color: isDark ? '#c084fc' : '#3b82f6', fontStyle: 'italic', fontWeight: 700 }}>
            🔍 Scanning video for available faces...
          </div>
        )}

        {/* Video container */}
        <div style={{ position: 'relative', width: '100%', backgroundColor: '#000000', borderRadius: '16px', overflow: 'hidden', minHeight: '260px', display: 'flex', justifyContent: 'center', alignItems: 'center', border: isDark ? '1px solid rgba(255,255,255,0.1)' : '1px solid #ebdcd5' }}>
          {videoUrl ? (
            <>
              <video
                ref={videoRef}
                src={videoUrl}
                controls
                playsInline
                preload="auto"
                onLoadedData={() => {
                  if (videoRef.current && canvasRef.current) {
                    canvasRef.current.width = videoRef.current.videoWidth || 640;
                    canvasRef.current.height = videoRef.current.videoHeight || 360;
                  }
                }}
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                style={{ width: '100%', maxHeight: '450px', display: 'block', objectFit: 'contain' }}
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
                  objectFit: 'contain',
                }}
              />
            </>
          ) : (
            <div style={{ color: '#888888', fontSize: '14px', padding: '40px', textAlign: 'center' }}>
              Upload a video file to start tracking
            </div>
          )}
        </div>

        {/* Mode selection */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '14px', backgroundColor: isDark ? 'rgba(255, 255, 255, 0.03)' : '#faf6f4', padding: '16px', borderRadius: '16px', border: isDark ? '1px solid rgba(168, 85, 247, 0.2)' : '1px solid #ebdcd5' }}>
          <div style={{ display: 'flex', gap: '20px', alignItems: 'center', flexWrap: 'wrap' }}>
            <label style={{ fontSize: '13px', color: isDark ? '#f3f4f6' : '#6e625a', cursor: 'pointer', fontWeight: trackingMode === 'multi' ? 700 : 500 }}>
              <input
                type="radio"
                name="mode"
                checked={trackingMode === 'multi'}
                onChange={() => handleModeChange('multi')}
                style={{ marginRight: '8px', accentColor: isDark ? '#a855f7' : '#b279a7' }}
              />
              Multi-Face Tracking
            </label>
            <label style={{ fontSize: '13px', color: isDark ? '#f3f4f6' : '#6e625a', cursor: 'pointer', fontWeight: trackingMode === 'single' ? 700 : 500 }}>
              <input
                type="radio"
                name="mode"
                checked={trackingMode === 'single'}
                onChange={() => handleModeChange('single')}
                style={{ marginRight: '8px', accentColor: isDark ? '#38bdf8' : '#3b82f6' }}
              />
              Single Target Focus (Optimized & Fast)
            </label>
          </div>

          {trackingMode === 'single' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', borderTop: isDark ? '1px solid rgba(255,255,255,0.08)' : '1px solid #ebdcd5', paddingTop: '12px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px', fontSize: '13px', color: isDark ? '#9ca3af' : '#6e625a', flexWrap: 'wrap' }}>
                <span style={{ fontWeight: 600 }}>Select Target Face ID:</span>
                
                <select
                  value={targetFaceId}
                  onChange={(e) => setTargetFaceId(Number(e.target.value))}
                  style={{ padding: '8px 14px', borderRadius: '10px', border: isDark ? '1px solid rgba(168, 85, 247, 0.4)' : '1px solid #ebdcd5', background: isDark ? '#1a1f35' : '#FFFFFF', color: isDark ? '#c084fc' : '#3b82f6', fontWeight: 700, cursor: 'pointer' }}
                >
                  {availableFaceIds.length > 0 ? (
                    availableFaceIds.map((id) => (
                      <option key={id} value={id}>Face ID {id}</option>
                    ))
                  ) : (
                    <option value={0}>Face ID 0 (Upload video first)</option>
                  )}
                </select>

                <button
                  onClick={() => videoFile && detectFaces(videoFile)}
                  disabled={!videoFile || isDetecting}
                  style={{ padding: '8px 14px', fontSize: '12px', backgroundColor: isDark ? 'rgba(255,255,255,0.08)' : '#e5e7eb', color: isDark ? '#f3f4f6' : '#374151', border: 'none', borderRadius: '10px', cursor: 'pointer', fontWeight: 600 }}
                >
                  {isDetecting ? 'Scanning...' : 'Rescan Faces 🔄'}
                </button>
              </div>
            </div>
          )}
        </div>

        <button
          onClick={handleVideoSubmit}
          disabled={isProcessing || isDetecting || !videoFile}
          style={{
            padding: '14px 20px',
            backgroundColor: isProcessing 
              ? (isDark ? 'rgba(255,255,255,0.05)' : '#e0d6d1') 
              : (isDark ? '#a855f7' : '#b279a7'),
            color: '#FFFFFF',
            border: 'none',
            borderRadius: '16px',
            fontWeight: 700,
            fontSize: '14px',
            cursor: isProcessing || isDetecting ? 'not-allowed' : 'pointer',
            boxShadow: isDark && !isProcessing ? '0 0 20px rgba(168, 85, 247, 0.4)' : '0 8px 20px rgba(178, 121, 167, 0.3)',
            transition: 'all 0.3s ease',
          }}
        >
          {isProcessing ? 'Running Emotion Analysis...' : 'Run Video Emotion Analysis ⚡'}
        </button>
      </div>

      {/* Right side: Detailed Metrics & Full Probabilities */}
      {videoData && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '20px', maxHeight: '740px', overflowY: 'auto' }}>
          
          <div
            style={{
              backgroundColor: isDark ? 'rgba(255, 255, 255, 0.03)' : '#1e1e1e',
              borderRadius: '16px',
              padding: '18px 20px',
              boxShadow: '0 8px 24px rgba(0,0,0,0.15)',
              border: isDark ? '1px solid rgba(168, 85, 247, 0.2)' : 'none',
              display: 'flex',
              flexDirection: 'column',
              gap: '12px',
            }}
          >
            <h4 style={{ margin: 0, color: '#FFFFFF', fontSize: '15px', fontWeight: 700 }}>
              Export Analytics & Reports 📊
            </h4>
            <div style={{ display: 'flex', gap: '10px' }}>
              <button
                onClick={handleExportJSON}
                style={{ flex: 1, padding: '10px 14px', backgroundColor: '#1d4ed8', color: '#FFFFFF', border: 'none', borderRadius: '10px', fontWeight: 700, fontSize: '13px', cursor: 'pointer', boxShadow: '0 4px 12px rgba(29, 78, 216, 0.3)' }}
              >
                Export JSON
              </button>
              <button
                onClick={handleExportCSV}
                style={{ flex: 1, padding: '10px 14px', backgroundColor: '#15803d', color: '#FFFFFF', border: 'none', borderRadius: '10px', fontWeight: 700, fontSize: '13px', cursor: 'pointer', boxShadow: '0 4px 12px rgba(21, 128, 61, 0.3)' }}
              >
                Export CSV Summary
              </button>
            </div>
          </div>

          <div style={{ padding: '20px', backgroundColor: isDark ? 'rgba(255, 255, 255, 0.02)' : '#fcf8f6', borderRadius: '20px', border: isDark ? '1px solid rgba(255, 255, 255, 0.06)' : '1px solid #ebdcd5' }}>
            <h4 style={{ margin: '0 0 8px 0', fontSize: '16px', color: isDark ? '#f3f4f6' : '#6e625a', fontWeight: 700 }}>
              Live Frame Full Metrics ({currentActiveFrame?.faces?.length || 0} faces) 📊
            </h4>
            <div style={{ fontSize: '13px', color: isDark ? '#9ca3af' : '#a0938a', marginBottom: '16px' }}>
              Timestamp: <strong style={{ color: isDark ? '#c084fc' : '#b279a7' }}>{currentTime.toFixed(2)}s</strong> (Frame: {currentActiveFrame?.frame_number || 0})
            </div>

            {currentActiveFrame?.faces && currentActiveFrame.faces.length > 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                {currentActiveFrame.faces.map((face: any) => {
                  const isSelected = trackingMode === 'single' && face.face_id === targetFaceId;
                  return (
                    <div 
                      key={face.face_id} 
                      style={{ 
                        padding: '16px', 
                        backgroundColor: isSelected 
                          ? (isDark ? 'rgba(56, 189, 248, 0.08)' : '#eff6ff') 
                          : (isDark ? 'rgba(255, 255, 255, 0.03)' : '#FFFFFF'), 
                        borderRadius: '16px', 
                        border: isSelected 
                          ? (isDark ? '2px solid #38bdf8' : '2px solid #3b82f6') 
                          : (isDark ? '1px solid rgba(255, 255, 255, 0.08)' : '1px solid #ebdcd5'),
                        boxShadow: isSelected ? (isDark ? '0 0 20px rgba(56, 189, 248, 0.2)' : '0 4px 12px rgba(59, 130, 246, 0.15)') : 'none',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
                        <div>
                          <span style={{ fontSize: '11px', color: isSelected ? (isDark ? '#38bdf8' : '#3b82f6') : (isDark ? '#c084fc' : '#b279a7'), fontWeight: 700 }}>
                            Face ID: {face.face_id} {isSelected ? '⭐ (Target)' : ''}
                          </span>
                          <strong style={{ fontSize: '18px', color: isDark ? '#f3f4f6' : '#6e625a', display: 'block', textTransform: 'capitalize', fontWeight: 800 }}>
                            {face.dominant_emotion}
                          </strong>
                        </div>
                        <div style={{ textAlign: 'right' }}>
                          <span style={{ fontSize: '11px', color: isDark ? '#9ca3af' : '#a0938a', display: 'block' }}>Confidence</span>
                          <strong style={{ fontSize: '15px', color: isDark ? '#f3f4f6' : '#6e625a', fontWeight: 700 }}>
                            {(face.confidence * 100).toFixed(1)}%
                          </strong>
                        </div>
                      </div>

                      {/* Валентність та Збудження (Valence & Arousal) */}
                      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px', marginBottom: '14px' }}>
                        <div style={{ padding: '10px', backgroundColor: isDark ? 'rgba(255, 255, 255, 0.02)' : '#faf6f4', borderRadius: '12px', border: isDark ? '1px solid rgba(255,255,255,0.05)' : '1px solid #f0e6e1' }}>
                          <div style={{ fontSize: '11px', color: isDark ? '#9ca3af' : '#a0938a', marginBottom: '2px' }}>Valence</div>
                          <div style={{ fontSize: '15px', fontWeight: 700, color: isDark ? '#f3f4f6' : '#6e625a' }}>
                            {face.valence !== undefined && face.valence !== null ? Number(face.valence).toFixed(4) : 'N/A'}
                          </div>
                        </div>
                        <div style={{ padding: '10px', backgroundColor: isDark ? 'rgba(255, 255, 255, 0.02)' : '#faf6f4', borderRadius: '12px', border: isDark ? '1px solid rgba(255,255,255,0.05)' : '1px solid #f0e6e1' }}>
                          <div style={{ fontSize: '11px', color: isDark ? '#9ca3af' : '#a0938a', marginBottom: '2px' }}>Arousal</div>
                          <div style={{ fontSize: '15px', fontWeight: 700, color: isDark ? '#f3f4f6' : '#6e625a' }}>
                            {face.arousal !== undefined && face.arousal !== null ? Number(face.arousal).toFixed(4) : 'N/A'}
                          </div>
                        </div>
                      </div>

                      {/* Повний розподіл імовірностей по всіх емоціях */}
                      {face.probabilities && typeof face.probabilities === 'object' && (
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', borderTop: isDark ? '1px solid rgba(255,255,255,0.08)' : '1px solid #f0e6e1', paddingTop: '12px' }}>
                          <span style={{ fontSize: '12px', fontWeight: 700, color: isDark ? '#e5e7eb' : '#6e625a' }}>All Emotions Probabilities:</span>
                          {Object.entries(face.probabilities).map(([emotion, prob]: [string, any]) => {
                            const pct = (Number(prob) * 100).toFixed(1);
                            return (
                              <div key={emotion} style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>
                                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: isDark ? '#9ca3af' : '#6e625a', textTransform: 'capitalize', fontWeight: 500 }}>
                                  <span>{emotion}</span>
                                  <span style={{ fontWeight: 700 }}>{pct}%</span>
                                </div>
                                <div style={{ width: '100%', height: '6px', backgroundColor: isDark ? 'rgba(255,255,255,0.06)' : '#f0e6e1', borderRadius: '3px', overflow: 'hidden' }}>
                                  <div style={{ width: `${pct}%`, height: '100%', backgroundColor: emotion === face.dominant_emotion ? (isDark ? '#38bdf8' : '#3b82f6') : (isDark ? '#a855f7' : '#b279a7'), borderRadius: '3px' }} />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            ) : (
              <div style={{ fontSize: '12px', color: isDark ? '#9ca3af' : '#a0938a', fontStyle: 'italic', marginTop: '10px' }}>
                No faces detected at this timestamp.
              </div>
            )}
          </div>

          <div style={{ padding: '18px', backgroundColor: isDark ? 'rgba(255, 255, 255, 0.02)' : '#fcf8f6', borderRadius: '16px', border: isDark ? '1px solid rgba(255, 255, 255, 0.06)' : '1px solid #ebdcd5' }}>
            <h4 style={{ margin: '0 0 8px 0', fontSize: '15px', color: isDark ? '#f3f4f6' : '#6e625a', fontWeight: 700 }}>Video Summary</h4>
            <p style={{ fontSize: '13px', margin: '4px 0', color: isDark ? '#9ca3af' : '#6e625a' }}>
              <strong>Dominant Emotion:</strong> <span style={{ color: isDark ? '#c084fc' : '#b279a7', textTransform: 'capitalize', fontWeight: 700 }}>{videoData.summary.dominant_emotion}</span>
            </p>
            <p style={{ fontSize: '13px', margin: '4px 0', color: isDark ? '#9ca3af' : '#6e625a' }}>
              <strong>Total Frames Analyzed:</strong> <strong style={{ color: isDark ? '#f3f4f6' : '#6e625a' }}>{videoData.summary.total_frames_analyzed}</strong>
            </p>
          </div>
        </div>
      )}
    </div>
  );
};