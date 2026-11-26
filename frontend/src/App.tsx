import React, { useState, useEffect } from 'react';
import { WebcamFeed } from './components/WebcamFeed';
import { EmotionPanel } from './components/EmotionPanel';
import { ReportExport } from './components/ReportExport';
import { AuthBar, UserProfile } from './components/AuthBar';
import { ImageUpload } from './components/ImageUpload';
import { VideoUpload } from './components/VideoUpload';
import {
  EmotionPredictionResponse,
  AnalyticsFrameData,
} from './types/prediction';

// Перевірка, чи JWT-токен існує та не прострочений
const isTokenValid = (token: string | null): boolean => {
  if (!token || token === 'undefined' || token === 'null') return false;
  try {
    const parts = token.split('.');
    if (parts.length !== 3) return true; // Якщо токен непрозорий (не JWT), вважаємо валідним до відповіді сервера
    const base64 = parts[1].replace(/-/g, '+').replace(/_/g, '/');
    const payload = JSON.parse(atob(base64));
    if (payload.exp && payload.exp * 1000 < Date.now()) {
      return false; // Термін дії токена вийшов
    }
    return true;
  } catch {
    return false;
  }
};

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'webcam' | 'images' | 'video'>('webcam');
  const [currentPrediction, setCurrentPrediction] =
    useState<EmotionPredictionResponse | null>(null);
  const [history, setHistory] = useState<AnalyticsFrameData[]>([]);

  // Збереження теми між перезавантаженнями
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    const savedTheme = localStorage.getItem('theme');
    return savedTheme === 'light' || savedTheme === 'dark' ? savedTheme : 'dark';
  });

  // Ініціалізація токена з перевіркою валідності
  const [token, setToken] = useState<string | null>(() => {
    const savedToken = localStorage.getItem('token');
    if (isTokenValid(savedToken)) {
      return savedToken;
    }
    localStorage.removeItem('token');
    localStorage.removeItem('user');
    return null;
  });

  // Ініціалізація профілю користувача з localStorage (щоб не зникав при F5)
  const [user, setUser] = useState<UserProfile | null>(() => {
    const savedToken = localStorage.getItem('token');
    if (!isTokenValid(savedToken)) return null;
    try {
      const savedUser = localStorage.getItem('user');
      return savedUser ? (JSON.parse(savedUser) as UserProfile) : null;
    } catch {
      return null;
    }
  });

  useEffect(() => {
    localStorage.setItem('theme', theme);
  }, [theme]);

  // Синхронізація авторизації між вкладками браузера
  useEffect(() => {
    const handleStorageChange = (e: StorageEvent) => {
      if (e.key === 'token') {
        if (!e.newValue || !isTokenValid(e.newValue)) {
          setToken(null);
          setUser(null);
        } else {
          setToken(e.newValue);
        }
      }
      if (e.key === 'user') {
        setUser(e.newValue ? JSON.parse(e.newValue) : null);
      }
    };

    window.addEventListener('storage', handleStorageChange);
    return () => window.removeEventListener('storage', handleStorageChange);
  }, []);

  const handleLoginSuccess = (userProfile: UserProfile, accessToken: string) => {
    setUser(userProfile);
    setToken(accessToken);
    localStorage.setItem('token', accessToken);
    localStorage.setItem('user', JSON.stringify(userProfile));
  };

  const handleLogout = () => {
    setUser(null);
    setToken(null);
    setHistory([]);
    setCurrentPrediction(null);
    localStorage.removeItem('token');
    localStorage.removeItem('user');
  };

  const handlePredictionUpdate = (
    prediction: EmotionPredictionResponse | null
  ) => {
    setCurrentPrediction(prediction);

    if (prediction) {
      const newFrame: AnalyticsFrameData = {
        timestamp: new Date().toLocaleTimeString(),
        dominant_emotion: prediction.dominant_emotion,
        confidence: prediction.confidence,
        valence: prediction.valence,
        arousal: prediction.arousal,
        probabilities: prediction.probabilities,
      };

      setHistory((prev) => [...prev.slice(-29), newFrame]);
    }
  };

  const t = {
    bg: theme === 'dark'
      ? 'radial-gradient(circle at 10% 20%, #0a0c14 0%, #050609 90%)'
      : 'radial-gradient(circle at 10% 20%, #f8f3f0 0%, #f0e8e3 90%)',
    textColor: theme === 'dark' ? '#f3f4f6' : '#3d322c',
    subText: theme === 'dark' ? '#9ca3af' : '#9e8c83',
    headerBg: theme === 'dark' ? 'rgba(13, 17, 28, 0.75)' : 'rgba(255, 255, 255, 0.75)',
    headerBorder: theme === 'dark' ? 'rgba(168, 85, 247, 0.2)' : 'rgba(255, 255, 255, 0.9)',
    headerShadow: theme === 'dark'
      ? '0 20px 50px -15px rgba(0, 0, 0, 0.7), 0 0 30px rgba(168, 85, 247, 0.08), inset 0 1px 0 rgba(255,255,255,0.08)'
      : '0 20px 40px -15px rgba(140, 120, 110, 0.12), inset 0 1px 0 rgba(255,255,255,1)',
    navBg: theme === 'dark' ? 'rgba(13, 17, 28, 0.65)' : 'rgba(255, 255, 255, 0.65)',
    navBorder: theme === 'dark' ? 'rgba(255, 255, 255, 0.08)' : 'rgba(255, 255, 255, 0.8)',
    activeTabBg: theme === 'dark' ? 'linear-gradient(135deg, #a855f7 0%, #6366f1 100%)' : '#b279a7',
    activeTabShadow: theme === 'dark'
      ? '0 0 25px rgba(168, 85, 247, 0.5), inset 0 1px 1px rgba(255,255,255,0.4)'
      : '0 10px 25px rgba(178, 121, 167, 0.4), inset 0 1px 1px rgba(255,255,255,0.5)',
    tabColor: theme === 'dark' ? '#9ca3af' : '#6e6057',
  };

  // 🛑 СУВОРА ПЕРЕВІРКА: якщо немає валідного токена АБО профілю — показуємо екран входу
  if (!token || !user) {
    return (
      <div
        style={{
          minHeight: '100vh',
          background: t.bg,
          color: t.textColor,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          padding: '20px',
          fontFamily: "'Inter', system-ui, -apple-system, sans-serif",
          position: 'relative',
          overflow: 'hidden',
        }}
      >
        <div style={{
          position: 'fixed',
          top: '-100px',
          right: '-100px',
          width: '500px',
          height: '500px',
          background: theme === 'dark'
            ? 'radial-gradient(circle, rgba(168,85,247,0.18) 0%, rgba(0,0,0,0) 70%)'
            : 'radial-gradient(circle, rgba(178,121,167,0.18) 0%, rgba(255,255,255,0) 70%)',
          borderRadius: '50%',
          filter: 'blur(60px)',
          pointerEvents: 'none',
        }} />

        <div style={{
          background: t.headerBg,
          backdropFilter: 'blur(24px)',
          border: `1px solid ${t.headerBorder}`,
          borderRadius: '28px',
          padding: 'clamp(30px, 5vw, 50px)',
          maxWidth: '520px',
          width: '100%',
          textAlign: 'center',
          boxShadow: t.headerShadow,
          zIndex: 1,
        }}>
          <div style={{
            width: '72px',
            height: '72px',
            borderRadius: '20px',
            background: theme === 'dark'
              ? 'linear-gradient(135deg, #a855f7 0%, #3b82f6 100%)'
              : 'linear-gradient(135deg, #b279a7 0%, #e0a9d8 100%)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            fontSize: '36px',
            margin: '0 auto 24px auto',
            boxShadow: theme === 'dark' ? '0 0 25px rgba(168, 85, 247, 0.6)' : '0 8px 20px rgba(178, 121, 167, 0.4)',
          }}>
            🧠
          </div>

          <h1 style={{
            fontSize: 'clamp(24px, 3vw, 32px)',
            fontWeight: 800,
            marginBottom: '12px',
            letterSpacing: '-0.5px'
          }}>
            Neural Emotion Intelligence
          </h1>

          <p style={{
            color: t.subText,
            fontSize: '14px',
            lineHeight: '1.6',
            marginBottom: '32px'
          }}>
            Будь ласка, увійдіть у систему за допомогою облікового запису Google, щоб отримати доступ до платформи аналізу емоцій на базі Feature Fusion.
          </p>

          <div style={{ display: 'flex', justifyContent: 'center', marginBottom: '24px' }}>
            <AuthBar
              user={null}
              onLoginSuccess={handleLoginSuccess}
              onLogout={handleLogout}
              theme={theme}
            />
          </div>

          <button
            onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
            style={{
              padding: '8px 16px',
              borderRadius: '12px',
              border: theme === 'dark' ? '1px solid rgba(168, 85, 247, 0.4)' : '1px solid rgba(178, 121, 167, 0.3)',
              backgroundColor: theme === 'dark' ? 'rgba(168, 85, 247, 0.1)' : 'rgba(255, 255, 255, 0.8)',
              color: theme === 'dark' ? '#c084fc' : '#b279a7',
              fontWeight: 600,
              fontSize: '12px',
              cursor: 'pointer',
              marginTop: '10px',
            }}
          >
            {theme === 'dark' ? '🌙 Switch to Clean Light' : '☀️ Switch to Neon Dark'}
          </button>
        </div>
      </div>
    );
  }

  // ✅ АВТОРИЗОВАНИЙ ІНТЕРФЕЙС
  return (
    <div
      style={{
        minHeight: '100vh',
        background: t.bg,
        color: t.textColor,
        padding: 'clamp(16px, 3vw, 40px)',
        boxSizing: 'border-box',
        fontFamily: "'Inter', system-ui, -apple-system, sans-serif",
        position: 'relative',
        overflowX: 'hidden',
        transition: 'background 0.4s ease, color 0.4s ease',
      }}
    >
      <div style={{
        position: 'fixed',
        top: '-150px',
        right: '-100px',
        width: '500px',
        height: '500px',
        background: theme === 'dark'
          ? 'radial-gradient(circle, rgba(168,85,247,0.18) 0%, rgba(0,0,0,0) 70%)'
          : 'radial-gradient(circle, rgba(178,121,167,0.18) 0%, rgba(255,255,255,0) 70%)',
        borderRadius: '50%',
        zIndex: 0,
        pointerEvents: 'none',
        filter: 'blur(60px)',
      }} />
      <div style={{
        position: 'fixed',
        bottom: '-100px',
        left: '-150px',
        width: '600px',
        height: '600px',
        background: theme === 'dark'
          ? 'radial-gradient(circle, rgba(59,130,246,0.15) 0%, rgba(0,0,0,0) 70%)'
          : 'radial-gradient(circle, rgba(59,130,246,0.1) 0%, rgba(255,255,255,0) 70%)',
        borderRadius: '50%',
        zIndex: 0,
        pointerEvents: 'none',
        filter: 'blur(70px)',
      }} />

      <div style={{ position: 'relative', zIndex: 1, maxWidth: '1440px', margin: '0 auto', width: '100%' }}>
        <header
          style={{
            background: t.headerBg,
            backdropFilter: 'blur(24px)',
            WebkitBackdropFilter: 'blur(24px)',
            border: `1px solid ${t.headerBorder}`,
            borderRadius: '24px',
            padding: 'clamp(16px, 2.5vw, 28px) clamp(20px, 3vw, 36px)',
            marginBottom: '24px',
            display: 'flex',
            flexWrap: 'wrap',
            gap: '20px',
            justifyContent: 'space-between',
            alignItems: 'center',
            boxShadow: t.headerShadow,
            transition: 'all 0.4s ease',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '18px' }}>
            <div style={{
              width: '52px',
              height: '52px',
              borderRadius: '16px',
              background: theme === 'dark'
                ? 'linear-gradient(135deg, #a855f7 0%, #3b82f6 100%)'
                : 'linear-gradient(135deg, #b279a7 0%, #e0a9d8 100%)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              fontSize: '24px',
              boxShadow: theme === 'dark' ? '0 0 20px rgba(168, 85, 247, 0.5)' : '0 8px 20px rgba(178, 121, 167, 0.3)',
              flexShrink: 0,
            }}>
              🧠
            </div>
            <div>
              <h1 style={{
                margin: 0,
                fontSize: 'clamp(20px, 2.2vw, 26px)',
                color: t.textColor,
                fontWeight: 800,
                letterSpacing: '-0.5px',
                display: 'flex',
                alignItems: 'center',
                flexWrap: 'wrap',
                gap: '10px'
              }}>
                Neural Emotion Intelligence
                <span style={{
                  fontSize: '11px',
                  padding: '3px 8px',
                  borderRadius: '20px',
                  backgroundColor: theme === 'dark' ? 'rgba(168, 85, 247, 0.2)' : 'rgba(178, 121, 167, 0.15)',
                  color: theme === 'dark' ? '#c084fc' : '#b279a7',
                  border: theme === 'dark' ? '1px solid rgba(168, 85, 247, 0.4)' : '1px solid rgba(178, 121, 167, 0.3)',
                  fontWeight: 700
                }}>
                  v2.0
                </span>
              </h1>
              <p style={{ margin: '4px 0 0 0', fontSize: 'clamp(11px, 1.2vw, 13px)', color: t.subText, fontWeight: 500 }}>
                Facial Emotion Classification Method Based on Feature Fusion
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '16px', flexWrap: 'wrap' }}>
            <button
              onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                padding: '10px 18px',
                borderRadius: '14px',
                border: theme === 'dark' ? '1px solid rgba(168, 85, 247, 0.4)' : '1px solid rgba(178, 121, 167, 0.3)',
                backgroundColor: theme === 'dark' ? 'rgba(168, 85, 247, 0.1)' : 'rgba(255, 255, 255, 0.8)',
                color: theme === 'dark' ? '#c084fc' : '#b279a7',
                fontWeight: 700,
                fontSize: '13px',
                cursor: 'pointer',
                boxShadow: theme === 'dark' ? '0 0 20px rgba(168, 85, 247, 0.25)' : '0 4px 12px rgba(0,0,0,0.04)',
                transition: 'all 0.3s ease',
              }}
            >
              {theme === 'dark' ? '🌙 Neon Dark' : '☀️ Clean Light'}
            </button>

            <AuthBar
              user={user}
              onLoginSuccess={handleLoginSuccess}
              onLogout={handleLogout}
              theme={theme}
            />
          </div>
        </header>

        <div style={{
          display: 'flex',
          gap: '10px',
          marginBottom: '32px',
          background: t.navBg,
          backdropFilter: 'blur(16px)',
          padding: '8px',
          borderRadius: '20px',
          width: 'fit-content',
          maxWidth: '100%',
          overflowX: 'auto',
          border: `1px solid ${t.navBorder}`,
          boxShadow: theme === 'dark' ? '0 8px 30px rgba(0, 0, 0, 0.4)' : '0 8px 30px rgba(140, 120, 110, 0.06)',
          transition: 'all 0.4s ease',
        }}>
          {[
            { id: 'webcam', label: '📷 Live Webcam Stream' },
            { id: 'images', label: '🖼️ Batch Image Upload' },
            { id: 'video', label: '🎥 Video File Analysis' },
          ].map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id as any)}
                style={{
                  padding: '10px 20px',
                  borderRadius: '14px',
                  border: 'none',
                  background: isActive ? t.activeTabBg : 'transparent',
                  color: isActive ? '#FFFFFF' : t.tabColor,
                  fontWeight: isActive ? 700 : 600,
                  fontSize: '13px',
                  cursor: 'pointer',
                  whiteSpace: 'nowrap',
                  transition: 'all 0.3s cubic-bezier(0.4, 0, 0.2, 1)',
                  boxShadow: isActive ? t.activeTabShadow : 'none',
                  transform: isActive ? 'translateY(-2px)' : 'none',
                  textShadow: isActive && theme === 'dark' ? '0 0 10px rgba(255,255,255,0.4)' : 'none',
                }}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <main
          style={{
            display: 'grid',
            gridTemplateColumns: activeTab === 'webcam' ? 'minmax(0, 1fr) minmax(320px, 380px)' : 'minmax(0, 1fr)',
            gap: '32px',
            alignItems: 'start',
          }}
          className="responsive-main-grid"
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: '24px', minWidth: 0 }}>
            {activeTab === 'webcam' && (
              <WebcamFeed
                onPredictionUpdate={handlePredictionUpdate}
                theme={theme}
              />
            )}

            {activeTab === 'images' && (
              <ImageUpload
                theme={theme}
              />
            )}

            {activeTab === 'video' && (
              <VideoUpload
                theme={theme}
              />
            )}
          </div>

          {activeTab === 'webcam' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '24px', minWidth: 0 }}>
              <EmotionPanel
                prediction={currentPrediction}
                theme={theme}
              />
              <ReportExport
                currentPrediction={currentPrediction}
                history={history}
                theme={theme}
              />
            </div>
          )}
        </main>
      </div>

      <style>{`
        @media (max-width: 1024px) {
          main.responsive-main-grid {
            grid-template-columns: 1fr !important;
          }
        }
      `}</style>
    </div>
  );
};

export default App;