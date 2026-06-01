/**
 * API client for communicating with the car accident detection backend.
 */
import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
});

// Upload video file
export const uploadVideo = async (formData) => {
  try {
    const response = await api.post('/api/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return response.data;
  } catch (error) {
    throw new Error(error.response?.data?.detail || 'Upload failed');
  }
};

// Get job status
export const getJobStatus = async (jobId) => {
  try {
    const response = await api.get(`/api/status/${jobId}`);
    return response.data;
  } catch (error) {
    throw new Error(error.response?.data?.detail || 'Failed to get status');
  }
};

// Get job results
export const getJobResult = async (jobId) => {
  try {
    const response = await api.get(`/api/result/${jobId}`);
    return response.data;
  } catch (error) {
    throw new Error(error.response?.data?.detail || 'Failed to get results');
  }
};

// Chat with bot about results
export const chatWithBot = async (jobId, question) => {
  try {
    const response = await api.post(`/api/chat/${jobId}`, {
      question: question,
    });
    return response.data;
  } catch (error) {
    throw new Error(error.response?.data?.detail || 'Chat failed');
  }
};

// Get thumbnail URL
export const getThumbnailUrl = (jobId, filename) => {
  return `${API_BASE_URL}/api/thumbnail/${jobId}/${filename}`;
};

// Get video URL
export const getVideoUrl = (videoPath) => {
  if (!videoPath) return null;
  return `${API_BASE_URL}${videoPath}`;
};

export default api;