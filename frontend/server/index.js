/**
 * Optional Express proxy server for development to avoid CORS issues.
 * This is an alternative to running the React app directly with Vite.
 */
const express = require('express');
const cors = require('cors');
const { createProxyMiddleware } = require('http-proxy-middleware');

const app = express();
const PORT = process.env.PORT || 3001;
const API_BASE_URL = process.env.API_BASE_URL || 'http://localhost:8000';

// Enable CORS
app.use(cors());

// Proxy API requests to FastAPI backend
app.use('/api', createProxyMiddleware({
  target: API_BASE_URL,
  changeOrigin: true,
  pathRewrite: {
    '^/api': '/api', // Keep the /api prefix
  },
  onError: (err, req, res) => {
    console.error('Proxy error:', err.message);
    res.status(500).json({ 
      error: 'Backend service unavailable',
      message: 'Please ensure the FastAPI backend is running on port 8000'
    });
  },
  logLevel: 'info'
}));

// Proxy static files (videos, thumbnails)
app.use('/static', createProxyMiddleware({
  target: API_BASE_URL,
  changeOrigin: true,
  logLevel: 'info'
}));

// Health check endpoint
app.get('/health', (req, res) => {
  res.json({ 
    status: 'ok', 
    timestamp: new Date().toISOString(),
    backend: API_BASE_URL 
  });
});

// Catch-all handler for frontend routes
app.get('*', (req, res) => {
  res.json({
    message: 'CCTV Accident Detector Proxy Server',
    note: 'This server proxies API calls to the FastAPI backend. Use the React frontend at http://localhost:3000',
    health: '/health',
    api: '/api/*',
    static: '/static/*'
  });
});

// Error handling middleware
app.use((err, req, res, next) => {
  console.error('Server error:', err);
  res.status(500).json({
    error: 'Internal server error',
    message: err.message
  });
});

app.listen(PORT, () => {
  console.log(`🚀 Proxy server running on http://localhost:${PORT}`);
  console.log(`📡 Proxying API requests to: ${API_BASE_URL}`);
  console.log(`🎯 Health check: http://localhost:${PORT}/health`);
  console.log(`⚠️  Note: This is optional. You can run the React app directly with Vite.`);
});