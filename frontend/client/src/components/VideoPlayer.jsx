/**
 * Video player component for displaying annotated videos.
 */
import React, { useState } from 'react';
import { getVideoUrl } from '../api';

const VideoPlayer = ({ videoPath, jobId }) => {
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  if (!videoPath) {
    return (
      <div className="video-player">
        <div className="no-video">
          <h3>📹 No Video Available</h3>
          <p>The annotated video is not ready yet or failed to generate.</p>
        </div>
      </div>
    );
  }

  const videoUrl = getVideoUrl(videoPath);

  const handleLoadStart = () => {
    setLoading(true);
    setError(null);
  };

  const handleLoadedData = () => {
    setLoading(false);
  };

  const handleError = (e) => {
    console.error('Video error:', e);
    setError('Failed to load video. Please check if the file exists.');
    setLoading(false);
  };

  return (
    <div className="video-player">
      <div className="video-header">
        <h3>📹 Annotated Video Results</h3>
        <p>Video shows detected cars with bounding boxes and track IDs</p>
      </div>

      <div className="video-container">
        {loading && (
          <div className="video-loading">
            <div className="loading-spinner"></div>
            <p>Loading video...</p>
          </div>
        )}

        {error ? (
          <div className="video-error">
            <h4>❌ Video Error</h4>
            <p>{error}</p>
            <button onClick={() => window.location.reload()}>
              🔄 Retry
            </button>
          </div>
        ) : (
          <video
            controls
            width="100%"
            height="auto"
            preload="metadata"
            onLoadStart={handleLoadStart}
            onLoadedData={handleLoadedData}
            onError={handleError}
            style={{ display: loading ? 'none' : 'block' }}
          >
            <source src={videoUrl} type="video/mp4" />
            Your browser does not support the video tag.
          </video>
        )}
      </div>

      <div className="video-info">
        <h4>🔍 What you're seeing:</h4>
        <ul>
          <li><strong>Green boxes:</strong> Detected cars with confidence scores</li>
          <li><strong>Track IDs:</strong> Numbers that follow cars across frames</li>
          <li><strong>Colors:</strong> Each tracked car has a unique color</li>
          <li><strong>Accidents:</strong> Look for sudden movements or overlapping cars</li>
        </ul>
      </div>

      <div className="video-controls-info">
        <h4>🎮 Video Controls:</h4>
        <ul>
          <li>Use the play/pause button to control playback</li>
          <li>Drag the progress bar to jump to specific moments</li>
          <li>Use fullscreen mode for better viewing</li>
          <li>Adjust volume or mute as needed</li>
        </ul>
      </div>
    </div>
  );
};

export default VideoPlayer;