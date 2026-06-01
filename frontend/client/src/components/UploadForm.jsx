/**
 * Video upload form component with processing parameters and speed optimizations.
 */
import React, { useState } from 'react';
import { uploadVideo } from '../api';

const UploadForm = ({ onUploadSuccess }) => {
  const [file, setFile] = useState(null);
  const [processingMode, setProcessingMode] = useState('fast');
  const [confidence, setConfidence] = useState(0.4);
  const [downsampleN, setDownsampleN] = useState(3);
  const [maxSide, setMaxSide] = useState(640);
  const [enableTracking, setEnableTracking] = useState(true);
  const [enableColors, setEnableColors] = useState(true);
  const [email, setEmail] = useState('');
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile && selectedFile.type.startsWith('video/')) {
      setFile(selectedFile);
      setError(null);
    } else {
      setError('Please select a valid video file');
      setFile(null);
    }
  };

  const handleProcessingModeChange = (mode) => {
    setProcessingMode(mode);
    
    // Auto-adjust parameters based on mode
    switch (mode) {
      case 'ultra_fast':
        setDownsampleN(15);
        setMaxSide(320);
        setConfidence(0.25);
        setEnableTracking(false);
        setEnableColors(false);
        break;
      case 'fast':
        setDownsampleN(5);
        setMaxSide(480);
        setConfidence(0.4);
        setEnableTracking(true);
        setEnableColors(true);
        break;
      case 'balanced':
        setDownsampleN(2);
        setMaxSide(640);
        setConfidence(0.5);
        setEnableTracking(true);
        setEnableColors(true);
        break;
      case 'quality':
        setDownsampleN(1);
        setMaxSide(800);
        setConfidence(0.5);
        setEnableTracking(true);
        setEnableColors(true);
        break;
      default:
        break;
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    
    if (!file) {
      setError('Please select a video file');
      return;
    }

    setUploading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('processing_mode', processingMode);
      formData.append('conf', confidence.toString());
      formData.append('downsample_n', downsampleN.toString());
      formData.append('max_side', maxSide.toString());
      formData.append('enable_tracking', enableTracking.toString());
      formData.append('enable_colors', enableColors.toString());
      if (email.trim()) {
        formData.append('email', email.trim());
      }

      const response = await uploadVideo(formData);
      onUploadSuccess(response.job_id, file.name);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="upload-form-container">
      <div className="upload-form">
        <h2>🚗 CCTV Car Accident Detector</h2>
        <p>Upload a video to detect cars and analyze potential accidents</p>
        
        <form onSubmit={handleSubmit}>
          {/* File Input */}
          <div className="form-group">
            <label htmlFor="video-file">
              📁 Select Video File *
            </label>
            <input
              id="video-file"
              type="file"
              accept="video/*"
              onChange={handleFileChange}
              disabled={uploading}
              required
            />
            {file && (
              <div className="file-info">
                Selected: {file.name} ({(file.size / 1024 / 1024).toFixed(2)} MB)
              </div>
            )}
          </div>

          {/* Processing Mode */}
          <div className="form-group">
            <label htmlFor="processing-mode">
              🚀 Processing Speed Mode:
            </label>
            <select
              id="processing-mode"
              value={processingMode}
              onChange={(e) => handleProcessingModeChange(e.target.value)}
              disabled={uploading}
            >
              <option value="ultra_fast">⚡ ULTRA FAST (10x speed, basic detection)</option>
              <option value="fast">🚀 Fast (5x speed, good detection)</option>
              <option value="balanced">⚖️ Balanced (2x speed, full features)</option>
              <option value="quality">🎯 Quality (1x speed, best accuracy)</option>
            </select>
            <div className="mode-info">
              {processingMode === 'ultra_fast' && (
                <small>⚡ ~30 seconds for 5-minute video! Basic car detection only.</small>
              )}
              {processingMode === 'fast' && (
                <small>🚀 ~1-2 minutes for 5-minute video. Good for most use cases.</small>
              )}
              {processingMode === 'balanced' && (
                <small>⚖️ ~3-5 minutes for 5-minute video. Full features with good speed.</small>
              )}
              {processingMode === 'quality' && (
                <small>🎯 ~10-15 minutes for 5-minute video. Best accuracy and all features.</small>
              )}
            </div>
          </div>

          {/* Advanced Settings - Only show for non-ultra-fast modes */}
          {processingMode !== 'ultra_fast' && (
            <details className="advanced-settings">
              <summary>⚙️ Advanced Settings</summary>
              
              {/* Confidence Threshold */}
              <div className="form-group">
                <label htmlFor="confidence">
                  🎯 Detection Confidence: {confidence}
                </label>
                <input
                  id="confidence"
                  type="range"
                  min="0.1"
                  max="0.9"
                  step="0.1"
                  value={confidence}
                  onChange={(e) => setConfidence(parseFloat(e.target.value))}
                  disabled={uploading}
                />
                <div className="range-labels">
                  <span>Low (0.1)</span>
                  <span>High (0.9)</span>
                </div>
              </div>

              {/* Downsample */}
              <div className="form-group">
                <label htmlFor="downsample">
                  ⚡ Process Every Nth Frame: {downsampleN}
                </label>
                <input
                  id="downsample"
                  type="range"
                  min="1"
                  max="10"
                  step="1"
                  value={downsampleN}
                  onChange={(e) => setDownsampleN(parseInt(e.target.value))}
                  disabled={uploading}
                />
                <div className="range-labels">
                  <span>Every frame (1)</span>
                  <span>Every 10th (10)</span>
                </div>
              </div>

              {/* Resolution */}
              <div className="form-group">
                <label htmlFor="max-side">
                  📏 Max Resolution: {maxSide}px
                </label>
                <select
                  id="max-side"
                  value={maxSide}
                  onChange={(e) => setMaxSide(parseInt(e.target.value))}
                  disabled={uploading}
                >
                  <option value={320}>320px (Fastest)</option>
                  <option value={480}>480px (Fast)</option>
                  <option value={640}>640px (Balanced)</option>
                  <option value={800}>800px (Quality)</option>
                  <option value={1024}>1024px (Best)</option>
                </select>
              </div>

              {/* Enable Tracking */}
              <div className="form-group checkbox-group">
                <label>
                  <input
                    type="checkbox"
                    checked={enableTracking}
                    onChange={(e) => setEnableTracking(e.target.checked)}
                    disabled={uploading}
                  />
                  🔍 Enable Car Tracking (slower but tracks individual cars)
                </label>
              </div>

              {/* Enable Colors */}
              <div className="form-group checkbox-group">
                <label>
                  <input
                    type="checkbox"
                    checked={enableColors}
                    onChange={(e) => setEnableColors(e.target.checked)}
                    disabled={uploading}
                  />
                  🎨 Enable Color Detection (slower but identifies car colors)
                </label>
              </div>
            </details>
          )}

          {/* Email */}
          <div className="form-group">
            <label htmlFor="email">
              📧 Email for Alerts (optional)
            </label>
            <input
              id="email"
              type="email"
              placeholder="your@email.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              disabled={uploading}
            />
          </div>

          {/* Error Display */}
          {error && (
            <div className="error-message">
              ❌ {error}
            </div>
          )}

          {/* Submit Button */}
          <button
            type="submit"
            disabled={uploading || !file}
            className={`submit-btn ${uploading ? 'uploading' : ''}`}
          >
            {uploading ? '🔄 Uploading & Processing...' : '🚀 Start Analysis'}
          </button>
        </form>

        <div className="help-text">
          <h4>💡 Tips for Speed:</h4>
          <ul>
            <li>⚡ Ultra Fast: 10x faster, basic detection only</li>
            <li>🚀 Fast Mode: 5x faster, good for most videos</li>
            <li>⚖️ Balanced: Best speed/quality compromise</li>
            <li>🎯 Quality: Best accuracy, takes longer</li>
            <li>📧 Email alerts work if SMTP is configured</li>
          </ul>
        </div>
      </div>
    </div>
  );
};

export default UploadForm;