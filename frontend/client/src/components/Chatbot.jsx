/**
 * Chatbot component for asking questions about video analysis results.
 */
import React, { useState, useRef, useEffect } from 'react';
import { chatWithBot, getThumbnailUrl } from '../api';

const Chatbot = ({ jobId, events }) => {
  const [messages, setMessages] = useState([
    {
      id: 1,
      sender: 'bot',
      text: '👋 Hi! I can answer questions about your video analysis. Try asking me about the accidents, cars, or specific timeframes.',
      timestamp: new Date(),
      refs: []
    }
  ]);
  const [inputText, setInputText] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef(null);

  const suggestedQuestions = [
    "When did the crash happen?",
    "How many cars were involved?",
    "List all events",
    "Show frames around 30 seconds",
    "How many cars were detected total?"
  ];

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const sendMessage = async (question = inputText) => {
    if (!question.trim()) return;

    // Add user message
    const userMessage = {
      id: Date.now(),
      sender: 'user',
      text: question,
      timestamp: new Date(),
      refs: []
    };

    setMessages(prev => [...prev, userMessage]);
    setInputText('');
    setIsLoading(true);

    try {
      // Get bot response
      const response = await chatWithBot(jobId, question);
      
      const botMessage = {
        id: Date.now() + 1,
        sender: 'bot',
        text: response.answer,
        timestamp: new Date(),
        refs: response.refs || [],
        confidence: response.confidence
      };

      setMessages(prev => [...prev, botMessage]);
    } catch (error) {
      const errorMessage = {
        id: Date.now() + 1,
        sender: 'bot',
        text: `Sorry, I encountered an error: ${error.message}`,
        timestamp: new Date(),
        refs: [],
        confidence: 0
      };

      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    sendMessage();
  };

  const handleSuggestedQuestion = (question) => {
    sendMessage(question);
  };

  const formatTimestamp = (timestamp) => {
    return timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  };

  const getConfidenceIndicator = (confidence) => {
    if (confidence >= 0.8) return '🟢';
    if (confidence >= 0.6) return '🟡';
    if (confidence > 0) return '🔴';
    return '';
  };

  return (
    <div className="chatbot">
      <div className="chatbot-header">
        <h3>🤖 AI Assistant</h3>
        <p>Ask me anything about your video analysis results</p>
      </div>

      <div className="chat-messages">
        {messages.map((message) => (
          <div 
            key={message.id} 
            className={`message ${message.sender}`}
          >
            <div className="message-content">
              <div className="message-text">
                {message.text}
                {message.confidence !== undefined && message.sender === 'bot' && (
                  <span className="confidence-indicator">
                    {getConfidenceIndicator(message.confidence)}
                  </span>
                )}
              </div>
              
              {message.refs && message.refs.length > 0 && (
                <div className="message-refs">
                  <p><strong>📎 Related Images:</strong></p>
                  <div className="ref-images">
                    {message.refs.map((ref, index) => (
                      <img
                        key={index}
                        src={ref}
                        alt={`Reference ${index + 1}`}
                        className="ref-thumbnail"
                        onClick={() => window.open(ref, '_blank')}
                        title="Click to view full size"
                      />
                    ))}
                  </div>
                </div>
              )}
              
              <div className="message-timestamp">
                {formatTimestamp(message.timestamp)}
              </div>
            </div>
          </div>
        ))}

        {isLoading && (
          <div className="message bot loading">
            <div className="message-content">
              <div className="typing-indicator">
                <span></span>
                <span></span>
                <span></span>
              </div>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Suggested Questions */}
      {messages.length === 1 && (
        <div className="suggested-questions">
          <p><strong>💡 Try asking:</strong></p>
          <div className="question-buttons">
            {suggestedQuestions.map((question, index) => (
              <button
                key={index}
                className="suggested-question"
                onClick={() => handleSuggestedQuestion(question)}
                disabled={isLoading}
              >
                {question}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Input Form */}
      <form onSubmit={handleSubmit} className="chat-input-form">
        <div className="input-container">
          <input
            type="text"
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Ask me about the video analysis..."
            disabled={isLoading}
            className="chat-input"
          />
          <button
            type="submit"
            disabled={isLoading || !inputText.trim()}
            className="send-button"
          >
            {isLoading ? '⏳' : '📤'}
          </button>
        </div>
      </form>

      {/* Usage Tips */}
      <div className="chatbot-tips">
        <details>
          <summary>💡 Tips for better questions</summary>
          <ul>
            <li>Ask about specific times: "What happened at 1:30?"</li>
            <li>Request counts: "How many cars were detected?"</li>
            <li>Get event lists: "Show me all accidents"</li>
            <li>Ask for details: "Tell me about the first crash"</li>
            <li>Request images: "Show me frames around 2 minutes"</li>
          </ul>
        </details>
      </div>
    </div>
  );
};

export default Chatbot;