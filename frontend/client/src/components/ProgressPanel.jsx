/**
 * Progress panel component for monitoring video processing status.
 */
import React, { useState, useEffect } from 'react';
import { getJobStatus } from '../api';

const ProgressPanel = ({ jobId, fileName, onComplete }) => {
  const [status, setStatus] = useState(null);
  const [error, setError] = useState(null);
  const [retryCount, setRetryCount] = useState(0);
  const maxRetries = 3;

  useEffect(() => {
    if (!jobId) return;

    const pollInterval = setInterval(async () => {
      try {
        const statusData = await getJobStatus(jobId);
        setStatus(statusData);
        setError(null);
        setRetryCount(0);

        // If completed or failed, stop polling and notify parent
        if (statusData.status === 'completed' || statusData.status === 'failed') {
          clearInterval(pollInterval);
          if (statusData.status === 'completed') {
            onComplete();
          }
        }
      } catch (err) {
        console.error('Status polling error:', err);
        setRetryCount(prev => prev + 1);
        
        if (retryCount >= maxRetries) {
          setError(`Failed to get status: ${err.message}`);
          clearInterval(pollInterval);
        }
      }
    }, 1000); // Poll every second

    return () => clearInterval(pollInterval);
  }, [jobId, onComplete, retryCount]);

  if (!status && !error) {
    return (
      <div className="progress-panel">
        <div className="progress-header">
          <h3>🔄 Initializing...</h3>
          <p>Job ID: {jobId}</p>
          <p>File: {fileName}</p>
        </div>
        <div className="loading-spinner"></div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="progress-panel error">
        <div className="progress-header">
          <h3>❌ Error</h3>
          <p>Job ID: {jobId}</p>
        </div>
        <div className="error-message">{error}</div>
        <button onClick={() => window.location.reload()}>
          🔄 Retry
        </button>
      </div>
    );
  }

  const getStatusIcon = (status) => {
    switch (status) {
      case 'started': return '🚀';
      case 'processing': return '⚙️';
      case 'completed': return '✅';
      case 'failed': return '❌';
      default: return '❓';
    }
  };

  const getStatusMessage = () => {
    if (status.message) return status.message;
    
    switch (status.status) {
      case 'started': return 'Processing started...';
      case 'processing': return 'Analyzing video for cars and accidents...';
      case 'completed': return 'Analysis completed successfully!';
      case 'failed': return 'Processing failed';
      default: return 'Unknown status';
    }
  };

  const progressPercentage = Math.round(status.progress * 100);

  return (
    <div className="progress-panel">
      <div className="progress-header">
        <h3>
          {getStatusIcon(status.status)} Processing Video
        </h3>
        <p><strong>Job ID:</strong> {jobId}</p>
        <p><strong>File:</strong> {fileName}</p>
      </div>

      <div className="progress-section">
        <div className="progress-bar-container">
          <div className="progress-bar">
            <div 
              className="progress-fill"
              style={{ width: `${progressPercentage}%` }}
            ></div>
          </div>
          <div className="progress-text">
            {progressPercentage}% Complete
          </div>
        </div>

        <div className="status-details">
          <p><strong>Status:</strong> {status.status.toUpperCase()}</p>
          <p><strong>Message:</strong> {getStatusMessage()}</p>
          
          {status.current_frame > 0 && status.total_frames > 0 && (
            <p>
              <strong>Frames:</strong> {status.current_frame} / {status.total_frames}
            </p>
          )}
        </div>
      </div>

      {status.status === 'processing' && (
        <div className="processing-info">
          <h4>🔍 What's happening:</h4>
          <ul>
            <li>✓ Loading AI model (Faster R-CNN)</li>
            <li>✓ Processing video frames</li>
            <li>✓ Detecting cars in each frame</li>
            <li>✓ Tracking car movements</li>
            <li>✓ Analyzing for potential accidents</li>
            <li>✓ Creating annotated video</li>
          </ul>
        </div>
      )}

      {status.status === 'completed' && (
        <div className="completion-notice">
          <h4>🎉 Processing Complete!</h4>
          <p>Your video has been analyzed. Click below to view results.</p>
          <button onClick={onComplete} className="view-results-btn">
            📊 View Results
          </button>
        </div>
      )}

      {status.status === 'failed' && (
        <div className="failure-notice">
          <h4>❌ Processing Failed</h4>
          <p>There was an error processing your video.</p>
          <button onClick={() => window.location.reload()}>
            🔄 Try Again
          </button>
        </div>
      )}
    </div>
  );
};

export default ProgressPanel;