/**
 * Event log component for displaying detected accidents and events.
 */
import React, { useState } from 'react';
import { getThumbnailUrl } from '../api';

const EventLog = ({ events, jobId }) => {
  const [selectedEvent, setSelectedEvent] = useState(null);
  const [imageError, setImageError] = useState({});

  if (!events || events.length === 0) {
    return (
      <div className="event-log">
        <div className="event-header">
          <h3>📋 Event Log</h3>
          <p>No accident events detected</p>
        </div>
        <div className="no-events">
          <div className="no-events-icon">✅</div>
          <h4>All Clear!</h4>
          <p>No accidents or collisions were detected in this video.</p>
          <div className="safety-tips">
            <h5>💡 This could mean:</h5>
            <ul>
              <li>Traffic was flowing safely</li>
              <li>No sudden braking or collisions occurred</li>
              <li>Cars maintained safe distances</li>
              <li>Video quality was good for detection</li>
            </ul>
          </div>
        </div>
      </div>
    );
  }

  const formatTimestamp = (timestamp) => {
    const minutes = Math.floor(timestamp / 60);
    const seconds = Math.floor(timestamp % 60);
    const milliseconds = Math.floor((timestamp % 1) * 1000);
    return `${minutes}:${seconds.toString().padStart(2, '0')}.${milliseconds.toString().padStart(3, '0')}`;
  };

  const getConfidenceColor = (confidence) => {
    if (confidence >= 0.8) return '#ff4444'; // High confidence - red
    if (confidence >= 0.6) return '#ff8800'; // Medium confidence - orange
    return '#ffaa00'; // Low confidence - yellow
  };

  const handleImageError = (eventId) => {
    setImageError(prev => ({ ...prev, [eventId]: true }));
  };

  const openEventDetails = (event) => {
    setSelectedEvent(event);
  };

  const closeEventDetails = () => {
    setSelectedEvent(null);
  };

  return (
    <div className="event-log">
      <div className="event-header">
        <h3>🚨 Accident Events Detected</h3>
        <p>{events.length} potential accident{events.length !== 1 ? 's' : ''} found</p>
      </div>

      <div className="events-list">
        {events.map((event, index) => (
          <div key={event.event_id} className="event-item">
            <div className="event-number">#{index + 1}</div>
            
            <div className="event-details">
              <div className="event-main-info">
                <h4>🚗 Car Accident Detected</h4>
                <div className="event-metadata">
                  <span className="timestamp">
                    ⏰ {formatTimestamp(event.timestamp)}
                  </span>
                  <span className="frame">
                    🎬 Frame {event.impact_frame}
                  </span>
                  <span 
                    className="confidence"
                    style={{ backgroundColor: getConfidenceColor(event.confidence) }}
                  >
                    🎯 {Math.round(event.confidence * 100)}% confidence
                  </span>
                </div>
              </div>

              <div className="event-analysis">
                <p><strong>Involved Cars:</strong> {event.involved_tracks.length} vehicles (IDs: {event.involved_tracks.join(', ')})</p>
                <p><strong>Collision Overlap:</strong> {Math.round(event.iou * 100)}% IoU</p>
                <p><strong>Detection Reason:</strong> {event.reason}</p>
              </div>

              {event.snapshot_path && (
                <div className="event-thumbnail">
                  {!imageError[event.event_id] ? (
                    <img
                      src={getThumbnailUrl(jobId, event.snapshot_path.split('/').pop())}
                      alt={`Accident at ${formatTimestamp(event.timestamp)}`}
                      onClick={() => openEventDetails(event)}
                      onError={() => handleImageError(event.event_id)}
                      className="thumbnail-image"
                      title="Click to view larger"
                    />
                  ) : (
                    <div className="thumbnail-placeholder">
                      📷 Image not available
                    </div>
                  )}
                </div>
              )}

              <button 
                className="view-details-btn"
                onClick={() => openEventDetails(event)}
              >
                👁️ View Details
              </button>
            </div>
          </div>
        ))}
      </div>

      {/* Event Details Modal */}
      {selectedEvent && (
        <div className="event-modal-overlay" onClick={closeEventDetails}>
          <div className="event-modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>🚨 Accident Details</h3>
              <button className="close-btn" onClick={closeEventDetails}>×</button>
            </div>
            
            <div className="modal-content">
              <div className="modal-info">
                <h4>Event Information</h4>
                <table>
                  <tbody>
                    <tr>
                      <td><strong>Time:</strong></td>
                      <td>{formatTimestamp(selectedEvent.timestamp)}</td>
                    </tr>
                    <tr>
                      <td><strong>Frame:</strong></td>
                      <td>{selectedEvent.impact_frame}</td>
                    </tr>
                    <tr>
                      <td><strong>Confidence:</strong></td>
                      <td style={{ color: getConfidenceColor(selectedEvent.confidence) }}>
                        {Math.round(selectedEvent.confidence * 100)}%
                      </td>
                    </tr>
                    <tr>
                      <td><strong>Cars Involved:</strong></td>
                      <td>{selectedEvent.involved_tracks.join(', ')}</td>
                    </tr>
                    <tr>
                      <td><strong>IoU Overlap:</strong></td>
                      <td>{Math.round(selectedEvent.iou * 100)}%</td>
                    </tr>
                    <tr>
                      <td><strong>Reason:</strong></td>
                      <td>{selectedEvent.reason}</td>
                    </tr>
                  </tbody>
                </table>
              </div>

              {selectedEvent.snapshot_path && !imageError[selectedEvent.event_id] && (
                <div className="modal-image">
                  <h4>Snapshot</h4>
                  <img
                    src={getThumbnailUrl(jobId, selectedEvent.snapshot_path.split('/').pop())}
                    alt={`Accident at ${formatTimestamp(selectedEvent.timestamp)}`}
                    className="full-snapshot"
                  />
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      <div className="event-summary">
        <h4>📊 Summary</h4>
        <p>
          Analysis detected <strong>{events.length}</strong> potential accident event{events.length !== 1 ? 's' : ''}.
          Each event represents a moment where cars showed signs of collision or dangerous proximity.
        </p>
        
        <div className="confidence-legend">
          <h5>🎯 Confidence Levels:</h5>
          <div className="legend-items">
            <span className="legend-item">
              <span className="legend-color" style={{ backgroundColor: '#ff4444' }}></span>
              High (80%+) - Very likely accident
            </span>
            <span className="legend-item">
              <span className="legend-color" style={{ backgroundColor: '#ff8800' }}></span>
              Medium (60-80%) - Probable incident
            </span>
            <span className="legend-item">
              <span className="legend-color" style={{ backgroundColor: '#ffaa00' }}></span>
              Low (below 60%) - Possible event
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default EventLog;