import React, { useState, useEffect } from 'react';
import { GoogleLogin, googleLogout } from '@react-oauth/google';

export interface UserProfile {
  id: number;
  email: string;
  name: string;
  picture: string;
  role: 'user' | 'admin';
}

interface AuthBarProps {
  user: UserProfile | null;
  onLoginSuccess: (user: UserProfile, token: string) => void;
  onLogout: () => void;
  theme?: 'light' | 'dark';
}

const API_BASE_URL = (
  import.meta.env.VITE_API_URL || 'http://localhost:8000'
).replace(/\/$/, '');

export const AuthBar: React.FC<AuthBarProps> = ({
  user,
  onLoginSuccess,
  onLogout,
  theme = 'dark',
}) => {
  const isDark = theme === 'dark';
  const [imgError, setImgError] = useState(false);
  const [isAuthenticating, setIsAuthenticating] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);

  useEffect(() => {
    setImgError(false);
  }, [user?.picture]);

  const handleGoogleSuccess = async (credentialResponse: any) => {
    if (!credentialResponse?.credential) {
      setAuthError('Не вдалося отримати токен від Google.');
      return;
    }

    setIsAuthenticating(true);
    setAuthError(null);

    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/auth/google`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ credential: credentialResponse.credential }),
      });
      const data = await response.json();

      if (response.ok && data.access_token && data.user) {
        setImgError(false);
        onLoginSuccess(data.user, data.access_token);
      } else {
        setAuthError(data.detail || 'Помилка авторизації на сервері.');
      }
    } catch (err) {
      console.error('Login Error:', err);
      setAuthError('Сервер авторизації недоступний.');
    } finally {
      setIsAuthenticating(false);
    }
  };

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'flex-end',
        gap: '6px',
      }}
    >
      {user ? (
        <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
          {user.picture && !imgError ? (
            <img
              src={user.picture}
              alt={user.name}
              referrerPolicy="no-referrer"
              style={{
                width: '38px',
                height: '38px',
                borderRadius: '50%',
                border: isDark
                  ? '2px solid rgba(168, 85, 247, 0.4)'
                  : '2px solid #b279a7',
                objectFit: 'cover',
                flexShrink: 0,
              }}
              onError={() => setImgError(true)}
            />
          ) : (
            <div
              style={{
                width: '38px',
                height: '38px',
                borderRadius: '50%',
                background: isDark
                  ? 'linear-gradient(135deg, #a855f7 0%, #6366f1 100%)'
                  : '#b279a7',
                color: '#fff',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontWeight: 700,
                fontSize: '15px',
                border: isDark
                  ? '2px solid rgba(168, 85, 247, 0.4)'
                  : '2px solid #b279a7',
                flexShrink: 0,
                boxShadow: isDark ? '0 0 12px rgba(168, 85, 247, 0.4)' : 'none',
              }}
            >
              {user.name ? user.name.charAt(0).toUpperCase() : 'U'}
            </div>
          )}

          <div style={{ textAlign: 'left' }}>
            <div
              style={{
                fontSize: '13px',
                fontWeight: 700,
                color: isDark ? '#f3f4f6' : '#4a403a',
              }}
            >
              {user.name} {user.role === 'admin' && '👑 (Admin)'}
            </div>
            <div
              style={{
                fontSize: '11px',
                color: isDark ? '#9ca3af' : '#a0938a',
                fontWeight: 500,
              }}
            >
              {user.email}
            </div>
          </div>

          <button
            onClick={() => {
              googleLogout();
              onLogout();
              setImgError(false);
              setAuthError(null);
            }}
            style={{
              padding: '8px 16px',
              backgroundColor: isDark ? 'rgba(239, 68, 68, 0.15)' : '#f7d6d0',
              color: isDark ? '#f87171' : '#c96f68',
              border: isDark ? '1px solid rgba(239, 68, 68, 0.3)' : 'none',
              borderRadius: '12px',
              fontSize: '12px',
              fontWeight: 700,
              cursor: 'pointer',
              transition: 'all 0.3s ease',
            }}
          >
            Sign Out
          </button>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '8px' }}>
          {isAuthenticating ? (
            <span
              style={{
                fontSize: '13px',
                fontWeight: 600,
                color: isDark ? '#c084fc' : '#b279a7',
              }}
            >
              Виконується вхід...
            </span>
          ) : (
            <GoogleLogin
              onSuccess={handleGoogleSuccess}
              onError={() => setAuthError('Не вдалося увійти через Google.')}
              theme={isDark ? 'filled_black' : 'outline'}
              shape="pill"
            />
          )}

          {authError && (
            <span style={{ fontSize: '12px', color: '#ef4444', fontWeight: 600 }}>
              {authError}
            </span>
          )}
        </div>
      )}
    </div>
  );
};