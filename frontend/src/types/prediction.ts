// Імовірності для кожної з 7 базових емоцій
export interface EmotionProbabilities {
  angry: number;
  disgust: number;
  fear: number;
  happy: number;
  sad: number;
  surprise: number;
  neutral: number;
}

export type EmotionLabel = keyof EmotionProbabilities;

// Режим інференсу бекенда
export type InferenceMode = 'fast' | 'accurate';

// Один запис схожого обличчя з бази (синхронізовано з бекендом: SimilarFaceResult)
export interface SimilarFaceResult {
  id: number;
  image_name: string;
  emotion_label: string;
  confidence: number;
  distance: number;
  // True, якщо знайдене фото належить поточному користувачу
  is_mine: boolean;
}

// Відповідь ендпоінту /api/v1/predict (синхронізовано з бекендом: EmotionPredictionResponse)
export interface EmotionPredictionResponse {
  dominant_emotion: EmotionLabel;
  confidence: number;
  probabilities: EmotionProbabilities;

  // Різниця між першим і другим класом. Мале значення = модель невпевнена між двома емоціями.
  margin: number;

  // Евристика від імовірностей класів, НЕ навчена величина. Завжди true: показувати з позначкою.
  valence: number;        // [-1.0, 1.0]
  arousal: number;        // [-1.0, 1.0]
  valence_arousal_is_heuristic: boolean;

  bounding_box: [number, number, number, number]; // [x, y, width, height]
  fused_vector_dim: number;
  execution_provider: string;

  // Режим інференсу та стан геометрії
  inference_mode: InferenceMode;
  n_models: number;                // скільки моделей усереднено (1 або 3)
  geometry_available: boolean;     // false = ключових точок не було, результат з візуальної голови

  // Схожі обличчя з векторної бази (порожній список, якщо пошук не виконувався)
  similar_faces: SimilarFaceResult[];

  // Заповнюються лише для збережених фото авторизованого користувача
  record_id: number | null;
  is_public: boolean | null;

  // XAI-дані. null, якщо геометрії немає.
  landmarks: number[][] | null;            // [x, y] нормовані координати точок MediaPipe Face Mesh
  blendshapes: Record<string, number> | null; // коефіцієнти FACS-подібних активацій
}

// Координати однієї ключової точки (для майбутнього використання)
export interface LandmarkPoint {
  x: number;
  y: number;
  z?: number;
}

// Відповідь ендпоінту /api/v1/landmarks.
// УВАГА: бекенд повертає лише landmarks_count, bounding_box і blendshapes_count (без координат).
// Тип нижче описує бажаний контракт; якщо координати не додаватимете в бекенді, цей тип не використовувати.
export interface LandmarkResponse {
  landmarks_count: number;
  landmarks?: LandmarkPoint[];
  bounding_box: [number, number, number, number];
  blendshapes_count?: number;
}

// Один запис знайденого схожого обличчя з бази pgvector (ендпоінт /search, поки не реалізований)
export interface SearchResultRecord {
  record_id: number;
  image_name: string;
  emotion_label: string;
  similarity_score: number; // косинусна схожість
  image_url?: string;
}

// Відповідь ендпоінту /api/v1/search (поки не реалізований у роутері)
export interface SimilaritySearchResponse {
  top_k: number;
  results: SearchResultRecord[];
}

// Запис історії аналізу для графіків і звітів
export interface AnalyticsFrameData {
  timestamp: string;
  dominant_emotion: EmotionLabel;
  confidence: number;
  valence: number;
  arousal: number;
  probabilities: EmotionProbabilities;
  // Додаткові поля для аналітики (можуть бути відсутні в старих записах)
  margin?: number;
  geometry_available?: boolean;
  inference_mode?: InferenceMode;
}