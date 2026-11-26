export interface EmotionMeta {
  label: string;
  emoji: string;
  color: string;
}

export const EMOTION_META: Record<string, EmotionMeta> = {
  angry: { label: 'Angry', emoji: '🍓', color: '#f87171' },
  disgust: { label: 'Disgust', emoji: '🍑', color: '#fb923c' },
  fear: { label: 'Fear', emoji: '🌙', color: '#c084fc' },
  happy: { label: 'Happy', emoji: '✨', color: '#4ade80' },
  sad: { label: 'Sad', emoji: '🌧️', color: '#38bdf8' },
  surprise: { label: 'Surprise', emoji: '🌸', color: '#e879f9' },
  neutral: { label: 'Neutral', emoji: '☁️', color: '#cbd5e1' },
};

export const getEmotionMeta = (key: string): EmotionMeta =>
  EMOTION_META[key] ?? { label: key, emoji: '•', color: '#a78bfa' };