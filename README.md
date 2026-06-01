# CCTV Car Accident Detector

## 🚗 Overview

A complete full-stack application that uses AI to detect car accidents in CCTV footage. The system analyzes uploaded videos using computer vision, tracks cars across frames, detects potential accidents using heuristic analysis, and provides email alerts with a modern web interface.

## ✨ Features

- **🤖 AI-Powered Detection**: Uses pretrained Faster R-CNN (ResNet50-FPN) to detect cars only (COCO class 3)
- **🔍 Multi-Object Tracking**: Simple centroid + IoU-based tracking with Hungarian algorithm matching
- **🚨 Accident Detection**: Heuristic analysis using sudden deceleration + IoU spike detection
- **📧 Email Alerts**: Automatic SMTP email alerts with snapshots and GIF animations
- **🎥 Video Processing**: Stream-based processing to handle large videos without memory issues
- **💬 Chatbot Interface**: Rule-based chatbot to query analysis results
- **📊 Web Dashboard**: Modern React frontend with progress monitoring and results visualization
- **🐳 Docker Support**: Complete containerization with docker-compose
- **📱 Responsive Design**: Works on desktop and mobile devices

## 🏗️ Architecture

```
Frontend (React + Vite)
    ↓ HTTP API calls
Backend (FastAPI + Python)
    ↓ Background processing
AI Pipeline (PyTorch + OpenCV)
    ↓ Data storage
MongoDB + File System
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+
- MongoDB (or use Docker)
- Git

### Option 1: Docker Compose (Recommended)

1. **Clone and Navigate**
```bash
git clone <repository-url>
cd cctv_cars
```

2. **Set up Environment**
```bash
# Copy environment template
cp backend/.env.example backend/.env

# Edit backend/.env with your SMTP settings (optional)
# SMTP_HOST=smtp.gmail.com
# SMTP_PORT=587
# SMTP_USER=your-email@gmail.com
# SMTP_PASS=your-app-password
# ALERT_EMAIL_TO=alerts@yourcompany.com
```

3. **Start Services**
```bash
cd infra
docker-compose up -d
```

4. **Access the Application**
- Web UI: http://localhost:3000
- API Documentation: http://localhost:8000/docs
- MongoDB UI: http://localhost:8081 (admin/admin123)

### Option 2: Manual Setup

#### Backend Setup

```bash
# Navigate to backend
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r app/requirements.txt

# Set up environment
cp .env.example .env
# Edit .env with your settings

# Start MongoDB (if not using Docker)
# Option A: Local MongoDB
mongod --dbpath /path/to/data

# Option B: MongoDB in Docker
docker run -d -p 27017:27017 --name mongo mongo:7.0

# Start the backend
cd app
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

#### Frontend Setup

```bash
# Navigate to frontend
cd frontend/client

# Install dependencies
npm install

# Start development server
npm run dev
```

## 📝 Usage

### 1. Upload Video

1. Open http://localhost:3000
2. Select a video file (MP4, AVI, MOV, etc.)
3. Adjust parameters:
   - **Confidence**: Detection threshold (0.1-0.9)
   - **Frame Sampling**: Process every Nth frame
   - **Tracking**: Enable/disable car tracking
   - **Email**: Optional email for alerts

### 2. Monitor Progress

- Real-time progress bar
- Frame-by-frame processing status
- Current processing stage information

### 3. View Results

- **Annotated Video**: Cars highlighted with bounding boxes and track IDs
- **Event Log**: List of detected accidents with timestamps and confidence
- **Thumbnails**: Snapshot images of accident moments
- **Statistics**: Total cars detected, processing time

### 4. Ask Questions

Use the chatbot to query results:
```
"When did the crash happen?"
"How many cars were involved?"
"Show frames around 30 seconds"
"List all events"
```

## 🛠️ Configuration

### Detection Parameters

Edit `backend/.env` to adjust detection sensitivity:

```env
# AI Model settings
CONFIDENCE_THRESHOLD=0.5      # Higher = fewer false positives
DEVICE=auto                   # auto, cuda, cpu

# Accident detection thresholds
DECELERATION_THRESHOLD=-5.0   # Pixels/second² (more negative = more sensitive)
IOU_THRESHOLD=0.25            # Overlap threshold for collision detection

# Email settings
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=your-email@gmail.com
SMTP_PASS=your-app-password
ALERT_EMAIL_TO=alerts@company.com
```

### Upload Parameters

Adjust in the web interface:
- **Confidence**: 0.1 (sensitive) to 0.9 (strict)
- **Downsample**: 1 (every frame) to 5 (every 5th frame)
- **Tracking**: Enable for accident detection
- **Email**: Receive alerts for detected accidents

## 📊 API Reference

### Upload Video
```http
POST /api/upload
Content-Type: multipart/form-data

file: video file
conf: 0.5 (optional)
downsample_n: 1 (optional)
enable_tracking: true (optional)
email: user@example.com (optional)
```

### Check Status
```http
GET /api/status/{job_id}

Response:
{
  "job_id": "abc123",
  "status": "processing",
  "progress": 0.75,
  "current_frame": 150,
  "total_frames": 200
}
```

### Get Results
```http
GET /api/result/{job_id}

Response:
{
  "job_id": "abc123",
  "status": "completed",
  "annotated_video_path": "/static/abc123/annotated.mp4",
  "events": [...],
  "total_cars_detected": 5,
  "total_events": 2
}
```

### Chat with Bot
```http
POST /api/chat/{job_id}
Content-Type: application/json

{
  "question": "When did the crash happen?"
}

Response:
{
  "answer": "The accident was detected at 45.3 seconds",
  "refs": ["/api/thumbnail/abc123/snapshot.jpg"],
  "confidence": 0.9
}
```

## 🧪 Testing

Run the test suite:

```bash
# Install pytest
pip install pytest

# Run tests
cd tests
python -m pytest test_utils.py -v
python -m pytest test_tracker.py -v
```

## 🔧 Troubleshooting

### Common Issues

**1. CUDA/GPU Issues**
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Force CPU mode
export DEVICE=cpu
```

**2. Video Processing Errors**
- Ensure video codec is supported (H.264 recommended)
- Check file permissions and disk space
- Try reducing frame sampling (higher downsample_n)

**3. Email Alerts Not Working**
- Verify SMTP settings in `.env`
- For Gmail: Use app passwords, not regular password
- Check firewall settings for SMTP ports

**4. MongoDB Connection Issues**
```bash
# Check MongoDB status
docker ps | grep mongo

# Reset database
docker-compose down -v
docker-compose up -d
```

**5. Frontend Won't Connect**
- Ensure backend is running on port 8000
- Check CORS settings in main.py
- Verify API_BASE_URL in frontend

## 📈 Performance Tuning

### For Faster Processing
- Set `downsample_n=3` or `downsample_n=5`
- Use `DEVICE=cuda` if GPU available
- Reduce `CONFIDENCE_THRESHOLD` to 0.3-0.4

### For Better Accuracy
- Set `downsample_n=1` (process every frame)
- Increase `CONFIDENCE_THRESHOLD` to 0.7-0.8
- Enable tracking for better accident detection

### For Memory Efficiency
- Process smaller video segments
- Increase `downsample_n` for large videos
- Monitor Docker memory limits

## 🛡️ Security

- API endpoints have basic validation
- File uploads are restricted to video types
- MongoDB should be secured in production
- SMTP credentials should use app passwords
- Consider adding authentication for production use

## 🔮 Future Enhancements

- [ ] **Deep Learning Tracking**: Replace SimpleTracker with DeepSORT
- [ ] **Advanced Accident Detection**: Train custom ML models
- [ ] **Real-time Processing**: WebRTC streaming support
- [ ] **Multiple Camera Views**: Multi-camera synchronization
- [ ] **Cloud Deployment**: AWS/Azure deployment guides
- [ ] **User Authentication**: JWT-based user management
- [ ] **Analytics Dashboard**: Historical analysis and trends
- [ ] **Mobile App**: React Native mobile application

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is provided as-is for educational and demonstration purposes.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section above
2. Review the API documentation at `/docs`
3. Open an issue on the repository

---

**Built with ❤️ using:**
- **Backend**: FastAPI, PyTorch, OpenCV, MongoDB
- **Frontend**: React, Vite, Axios
- **AI**: Faster R-CNN (torchvision), Computer Vision
- **Infrastructure**: Docker, MongoDB, SMTP

**If anything is unclear, modify thresholds in `.env` or the job params.**