import { useState, useRef, useCallback, useEffect } from 'react';
import { predictEmotion } from '../api/client';
import { EmotionPredictionResponse, AnalyticsFrameData } from '../types/prediction';

export type InferenceMode = 'fast' | 'accurate';

/**
 * Webcam capture hook. Sends one frame every `fpsIntervalMs` milliseconds
 * to the backend and keeps the latest prediction and a short history.
 *
 * Frames are sent with source 'webcam', so the backend never stores them.
 *
 * @param fpsIntervalMs interval between frames sent to the backend
 * @param useTta        if true, the backend averages predictions of the
 *                      original and the mirrored frame (TTA). Default: false.
 * @param inferenceMode 'fast' (single model) or 'accurate' (ensemble). Default: 'fast'.
 */
export function useCamera(
  fpsIntervalMs: number = 300,
  useTta: boolean = false,
  inferenceMode: InferenceMode = 'fast'
) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  // True while a request is in flight: a new frame is skipped instead of queued.
  // Without this, the accurate mode (ensemble + slower inference) makes requests pile up.
  const inFlightRef = useRef<boolean>(false);

  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [isPaused, setIsPaused] = useState<boolean>(false);
  const [prediction, setPrediction] = useState<EmotionPredictionResponse | null>(null);
  const [history, setHistory] = useState<AnalyticsFrameData[]>([]);
  const [error, setError] = useState<string | null>(null);

  // Start the webcam stream
  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setIsStreaming(true);
        setIsPaused(false);
        setError(null);
      }
    } catch (err) {
      setError('Could not access the webcam. Please check the browser permissions.');
    }
  };

  // Stop the webcam stream
  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const stream = videoRef.current.srcObject as MediaStream;
      stream.getTracks().forEach((track) => track.stop());
      videoRef.current.srcObject = null;
    }
    setIsStreaming(false);
    setIsPaused(false);
    setPrediction(null);
  };

  // Toggle pause (freezes the current frame)
  const togglePause = () => {
    if (!videoRef.current) return;

    if (isPaused) {
      videoRef.current.play();
      setIsPaused(false);
    } else {
      videoRef.current.pause();
      setIsPaused(true);
    }
  };

  // Capture one frame, send it to the backend, and store the result
  const processFrame = useCallback(async () => {
    if (!videoRef.current || isPaused || !isStreaming) return;
    if (inFlightRef.current) return; // previous request still running: skip this frame

    const video = videoRef.current;
    if (video.videoWidth === 0 || video.videoHeight === 0) return;

    // Hidden temporary canvas used to produce a JPEG Blob
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = video.videoWidth;
    tempCanvas.height = video.videoHeight;
    const ctx = tempCanvas.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(video, 0, 0);

    inFlightRef.current = true;
    tempCanvas.toBlob(
      async (blob) => {
        if (!blob) {
          inFlightRef.current = false;
          return;
        }

        try {
          // source 'webcam': the frame is analyzed but never stored
          const result = await predictEmotion(
                                                blob,
                                                useTta,
                                                'webcam',
                                                false,          // isPublic (вебкамера не зберігається)
                                                'frame.jpg',    // filename
                                                inferenceMode   // режим
                                              );
          setPrediction(result);
          setError(null);

          // Add a history entry for the analytics charts
          const newFrame: AnalyticsFrameData = {
            timestamp: new Date().toLocaleTimeString(),
            dominant_emotion: result.dominant_emotion,
            confidence: result.confidence,
            valence: result.valence,
            arousal: result.arousal,
            probabilities: result.probabilities,
            margin: result.margin,
            geometry_available: result.geometry_available,
            inference_mode: result.inference_mode,
          };

          setHistory((prev) => [...prev.slice(-30), newFrame]); // keep the last 30 frames
        } catch (err) {
          // No face detected or request failed
          setPrediction(null);
        } finally {
          inFlightRef.current = false;
        }
      },
      'image/jpeg',
      0.85
    );
  }, [isPaused, isStreaming, useTta, inferenceMode]);

  // Send frames at a fixed interval
  useEffect(() => {
    if (!isStreaming || isPaused) return;

    const interval = setInterval(() => {
      processFrame();
    }, fpsIntervalMs);

    return () => clearInterval(interval);
  }, [isStreaming, isPaused, processFrame, fpsIntervalMs]);

  // Reset the in-flight guard when the camera stops, so a new session starts clean
  useEffect(() => {
    if (!isStreaming) inFlightRef.current = false;
  }, [isStreaming]);

  return {
    videoRef,
    canvasRef,
    isStreaming,
    isPaused,
    prediction,
    history,
    error,
    startCamera,
    stopCamera,
    togglePause,
  };
}