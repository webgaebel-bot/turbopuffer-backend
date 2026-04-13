# SonicMuse AI - Audio Synthesis Engine

AI-powered sound & music generation system using Turbopuffer vector search and ElevenLabs API.

## Quick Start

### Backend
```bash
cd backend
pip install -r requirements.txt
python main.py
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

## Tech Stack

- **Frontend**: React, Vite, Tailwind CSS
- **Backend**: FastAPI, Python
- **Vector DB**: Turbopuffer v2
- **Audio**: ElevenLabs API

## API Endpoints

- `POST /generate` - Generate audio from text
- `GET /health` - Health check
- `GET /audio/{filename}` - Serve audio files
