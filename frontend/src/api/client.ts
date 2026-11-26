import {
  EmotionPredictionResponse,
  LandmarkResponse,
  SimilaritySearchResponse,
} from '../types/prediction';

const API_BASE_URL = 'http://localhost:8000/api/v1';

/**
 * Source of the frame sent for analysis.
 * - 'photo':  an uploaded photo; stored in the user's account if logged in.
 * - 'webcam': a live frame; never stored.
 */
export type AnalysisSource = 'photo' | 'webcam';

/**
 * Inference mode of the backend.
 * - 'fast':     single model, lowest latency (default).
 * - 'accurate': ensemble of three models, about three times slower, higher accuracy.
 */
export type InferenceMode = 'fast' | 'accurate';

/**
 * Returns the Authorization header built from the token stored in localStorage.
 */
function getAuthHeaders(): Record<string, string> {
  const token = localStorage.getItem('token') || localStorage.getItem('access_token');
  return token ? { Authorization: `Bearer ${token}` } : {};
}

/**
 * Sends a frame or a photo to the backend for emotion recognition.
 *
 * @param imageBlob     the image to classify (JPEG Blob or File)
 * @param useTta        if true, the backend averages the predictions of the original and the
 *                      mirrored image (Test-Time Augmentation). Default: false.
 * @param source        'webcam' (default, not stored) or 'photo' (stored for logged-in users)
 * @param isPublic      only for photos: make the saved photo visible to similarity search.
 * @param filename      original file name, stored with the photo record.
 * @param inferenceMode 'fast' (default) or 'accurate' (ensemble of models).
 */
export async function predictEmotion(
  imageBlob: Blob,
  useTta: boolean = false,
  source: AnalysisSource = 'webcam',
  isPublic: boolean = false,
  filename: string = 'frame.jpg',
  inferenceMode: InferenceMode = 'fast'
): Promise<EmotionPredictionResponse> {
  const formData = new FormData();
  formData.append('file', imageBlob, filename);
  formData.append('source', source);
  formData.append('is_public', isPublic ? 'true' : 'false');
  formData.append('use_tta', useTta ? 'true' : 'false');
  formData.append('inference_mode', inferenceMode);

  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: getAuthHeaders(),
    body: formData,
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Emotion recognition failed.');
  }

  return response.json();
}

/**
 * Returns the facial landmark coordinates for the given image.
 */
export async function getLandmarks(imageBlob: Blob): Promise<LandmarkResponse> {
  const formData = new FormData();
  formData.append('file', imageBlob, 'frame.jpg');

  const response = await fetch(`${API_BASE_URL}/landmarks`, {
    method: 'POST',
    headers: getAuthHeaders(),
    body: formData,
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Failed to extract facial landmarks.');
  }

  return response.json();
}

/**
 * Performs a vector similarity search for similar faces in the pgvector database.
 *
 * Note: the backend route /search is not defined in the current router yet.
 * Keep this function only after the endpoint is added, or remove it.
 */
export async function searchSimilarFaces(
  imageBlob: Blob,
  topK: number = 5
): Promise<SimilaritySearchResponse> {
  const formData = new FormData();
  formData.append('file', imageBlob, 'search.jpg');

  const response = await fetch(`${API_BASE_URL}/search?top_k=${topK}`, {
    method: 'POST',
    headers: getAuthHeaders(),
    body: formData,
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Similar face search in pgvector failed.');
  }

  return response.json();
}