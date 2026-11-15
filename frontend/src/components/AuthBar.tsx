import React from 'react';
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

export const AuthAuthBar: React.FC<AuthBarProps> = ({
  user,
  onLoginSuccess,
  onLogout,
  theme = 'dark',
}) => {
  const isDark = theme === 'dark';

  const handleGoogleSuccess = async (credentialResponse: any) => {
    try {
      const response = await fetch('http://localhost:8000/api/v1/auth/google', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ credential: credentialResponse.credential }),
      });
      const data = await response.json();
      if (response.ok) {
        onLoginSuccess(data.user, data.access_token);
      }
    } catch (err) {
      console.error('Login Error:', err);
    }
  };

  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'flex-end',
      }}
    >
      {/* User Status / Login */}
      <div>
        {user ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
            <img
              src={user.picture}
              alt={user.name}
              style={{ 
                width: '38px', 
                height: '38px', 
                borderRadius: '50%',
                border: isDark ? '2px solid rgba(168, 85, 247, 0.4)' : '2px solid #b279a7',
                objectFit: 'cover',
              }}
            />
            <div style={{ textAlign: 'left' }}>
              <div style={{ fontSize: '13px', fontWeight: 700, color: isDark ? '#f3f4f6' : '#4a403a' }}>
                {user.name} {user.role === 'admin' && '👑 (Admin)'}
              </div>
              <div style={{ fontSize: '11px', color: isDark ? '#9ca3af' : '#a0938a', fontWeight: 500 }}>{user.email}</div>
            </div>
            <button
              onClick={() => {
                googleLogout();
                onLogout();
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
          <div style={{ display: 'flex', alignItems: 'center' }}>
            <GoogleLogin
              onSuccess={handleGoogleSuccess}
              onError={() => console.log('Login Failed')}
              useOneTap
              theme={isDark ? 'filled_black' : 'outline'}
              shape="pill"
            />
          </div>
        )}
      </div>
    </div>
  );
};

export { AuthAuthBar as AuthBar };