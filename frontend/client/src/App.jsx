/**
 * Main React application component for the CCTV Car Accident Detector.
 */
import React, { useState, useEffect } from 'react';
import UploadForm from './components/UploadForm';
import ProgressPanel from './components/ProgressPanel';
import VideoPlayer from './components/VideoPlayer';
import EventLog from './components/EventLog';
import Chatbot from './components/Chatbot';
import { getJobResult } from './api';
import './App.css';

function App() {
  const [currentView, setCurrentView] = useState('upload'); // 'upload', 'processing', 'results'
  const [jobId, setJobId] = useState(null);
  const [fileName, setFileName] = useState('');
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);

  // Handle successful upload
  const handleUploadSuccess = (newJobId, newFileName) => {
    setJobId(newJobId);
    setFileName(newFileName);
    setCurrentView('processing');
    setError(null);
  };

  // Handle processing completion
  const handleProcessingComplete = async () => {
    if (!jobId) return;

    try {
      const jobResults = await getJobResult(jobId);
      setResults(jobResults);
      setCurrentView('results');
    } catch (err) {
      setError(`Failed to load results: ${err.message}`);
    }
  };

  // Handle starting new analysis
  const handleNewAnalysis = () => {
    setCurrentView('upload');
    setJobId(null);
    setFileName('');
    setResults(null);
    setError(null);
  };

  // Auto-check for completion on job change
  useEffect(() => {
    if (jobId && currentView === 'processing') {
      // Set a timeout to check results after some time
      const timeoutId = setTimeout(() => {
        handleProcessingComplete();
      }, 5000); // Check after 5 seconds initially

      return () => clearTimeout(timeoutId);
    }
  }, [jobId, currentView]);

  return (
    <div className="App">
      <header className="app-header">
        <div className="header-content">
          <h1>🚗 CCTV Car Accident Detector</h1>
          <p>AI-powered accident detection and analysis system</p>
          
          {jobId && (
            <div className="job-info">
              <span>Job ID: {jobId}</span>
              {fileName && <span> | File: {fileName}</span>}
              <button 
                className="new-analysis-btn"
                onClick={handleNewAnalysis}
              >
                ➕ New Analysis
              </button>
            </div>
          )}
        </div>
      </header>

      <main className="app-main">
        {error && (
          <div className="error-banner">
            <strong>❌ Error:</strong> {error}
            <button onClick={() => setError(null)}>✕</button>
          </div>
        )}

        {currentView === 'upload' && (
          <section className="upload-section">
            <UploadForm onUploadSuccess={handleUploadSuccess} />
          </section>
        )}

        {currentView === 'processing' && (
          <section className="processing-section">
            <ProgressPanel
              jobId={jobId}
              fileName={fileName}
              onComplete={handleProcessingComplete}
            />
          </section>
        )}

        {currentView === 'results' && results && (
          <section className="results-section">
            <div className="results-header">
              <h2>📊 Analysis Results</h2>
              <div className="results-summary">
                <div className="summary-item">
                  <strong>{results.total_cars_detected}</strong>
                  <span>Cars Detected</span>
                </div>
                <div className="summary-item">
                  <strong>{results.total_events}</strong>
                  <span>Accidents Found</span>
                </div>
                <div className="summary-item">
                  <strong>{results.processing_time ? Math.round(results.processing_time) : 'N/A'}s</strong>
                  <span>Processing Time</span>
                </div>
              </div>
            </div>

            <div className="results-content">
              <div className="results-grid">
                {/* Video Player */}
                <div className="result-panel video-panel">
                  <VideoPlayer
                    videoPath={results.annotated_video_path}
                    jobId={jobId}
                  />
                </div>

                {/* Event Log */}
                <div className="result-panel events-panel">
                  <EventLog
                    events={results.events}
                    jobId={jobId}
                  />
                </div>

                {/* Chatbot */}
                <div className="result-panel chat-panel">
                  <Chatbot
                    jobId={jobId}
                    events={results.events}
                  />
                </div>
              </div>
            </div>
          </section>
        )}
      </main>

      <footer className="app-footer">
        <div className="footer-content">
          <p>
            © 2024 CCTV Car Accident Detector | 
            Powered by Faster R-CNN & Computer Vision | 
            <a href="#" onClick={(e) => { e.preventDefault(); alert('Demo application for accident detection in CCTV footage'); }}>
              About
            </a>
          </p>
          
          <div className="tech-stack">
            <span>Built with:</span>
            <span className="tech-item">React</span>
            <span className="tech-item">FastAPI</span>
            <span className="tech-item">PyTorch</span>
            <span className="tech-item">OpenCV</span>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;