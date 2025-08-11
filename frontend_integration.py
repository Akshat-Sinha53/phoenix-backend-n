"""
Frontend Integration Module for Phoenix Audio Intelligence Platform
Provides API endpoints to bridge the Next.js frontend with Streamlit backend
"""

import os
import sys
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
import asyncio
import tempfile
import shutil
from typing import List, Dict, Optional, Any
import json
import uuid
from datetime import datetime
import logging

# Add project directory to path
PROJECT_DIR = Path(__file__).parent
sys.path.insert(0, str(PROJECT_DIR))

# Import our modules
from config import (
    AudioConfig, ModelConfig, LanguageConfig, APIConfig,
    PROJECT_NAME, PROJECT_VERSION
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for models and processors
models = None
audio_processor = None

app = FastAPI(
    title=f"{PROJECT_NAME} API",
    description="REST API for Phoenix Audio Intelligence Platform",
    version=PROJECT_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware to allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],  # Add your Next.js URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store for processing tasks
processing_tasks: Dict[str, Dict[str, Any]] = {}

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global models, audio_processor
    logger.info("🚀 Starting Phoenix API server...")
    
    try:
        # Import and load models
        from app import load_models, AudioProcessor
        logger.info("Loading AI models...")
        models = load_models()
        
        if models:
            audio_processor = AudioProcessor(models)
            logger.info("✅ Models loaded successfully!")
        else:
            logger.error("❌ Failed to load models")
            
    except Exception as e:
        logger.error(f"Failed to initialize: {e}")
        models = None
        audio_processor = None

@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": f"Welcome to {PROJECT_NAME} API",
        "version": PROJECT_VERSION,
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if models else "unhealthy",
        "models_loaded": models is not None,
        "timestamp": datetime.now().isoformat(),
        "version": PROJECT_VERSION
    }

@app.get("/config")
async def get_config():
    """Get application configuration"""
    return {
        "supported_formats": AudioConfig.SUPPORTED_FORMATS,
        "max_file_size": AudioConfig.MAX_FILE_SIZE,
        "supported_languages": LanguageConfig.SUPPORTED_LANGUAGES,
        "default_target_language": LanguageConfig.DEFAULT_TARGET_LANGUAGE,
        "models": {
            "speech": ModelConfig.SPEECH_MODEL,
            "translation": ModelConfig.TRANSLATION_MODEL,
            "language_detection": ModelConfig.LANGUAGE_DETECTION_MODEL,
            "summarization": ModelConfig.SUMMARIZATION_MODEL
        }
    }

@app.post("/upload")
async def upload_audio(
    file: UploadFile = File(...),
    enable_translation: bool = True,
    enable_speaker_id: bool = True,
    enable_summary: bool = True,
    target_language: str = "en"
):
    """Upload and process a single audio file"""
    
    if not models or not audio_processor:
        raise HTTPException(status_code=503, detail="AI models not loaded")
    
    # Validate file
    if file.content_type not in ["audio/wav", "audio/mpeg", "audio/ogg", "audio/flac", "audio/webm", "audio/mp4"]:
        file_extension = file.filename.split('.')[-1].lower() if '.' in file.filename else ""
        if file_extension not in AudioConfig.SUPPORTED_FORMATS:
            raise HTTPException(status_code=400, detail=f"Unsupported file format: {file.content_type}")
    
    # Generate task ID
    task_id = str(uuid.uuid4())
    
    # Save uploaded file temporarily
    temp_dir = PROJECT_DIR / "temp"
    temp_dir.mkdir(exist_ok=True)
    
    temp_file = temp_dir / f"{task_id}_{file.filename}"
    
    try:
        # Save file
        with open(temp_file, "wb") as f:
            shutil.copyfileobj(file.file, f)
        
        # Process audio
        logger.info(f"Processing file: {file.filename} (Task: {task_id})")
        
        # Import processing function
        from app import process_audio_file
        import librosa
        import io
        
        # Load audio
        audio_data, sample_rate = librosa.load(str(temp_file), sr=None)
        
        # Process
        result = process_audio_file(
            audio_processor,
            audio_data, sample_rate, file.filename,
            enable_translation, enable_speaker_id, enable_summary,
            target_language
        )
        
        # Store result
        processing_tasks[task_id] = {
            "status": "completed",
            "result": result,
            "created_at": datetime.now().isoformat(),
            "filename": file.filename
        }
        
        # Clean up temp file
        if temp_file.exists():
            temp_file.unlink()
        
        return {
            "task_id": task_id,
            "status": "completed",
            "result": result
        }
        
    except Exception as e:
        # Clean up on error
        if temp_file.exists():
            temp_file.unlink()
            
        logger.error(f"Processing error for {file.filename}: {e}")
        
        processing_tasks[task_id] = {
            "status": "error",
            "error": str(e),
            "created_at": datetime.now().isoformat(),
            "filename": file.filename
        }
        
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.post("/batch-upload")
async def batch_upload_audio(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    enable_translation: bool = True,
    enable_speaker_id: bool = True,
    enable_summary: bool = True,
    target_language: str = "en"
):
    """Upload and process multiple audio files"""
    
    if not models or not audio_processor:
        raise HTTPException(status_code=503, detail="AI models not loaded")
    
    if len(files) > 10:  # Limit batch size
        raise HTTPException(status_code=400, detail="Too many files. Maximum 10 files per batch.")
    
    # Generate batch ID
    batch_id = str(uuid.uuid4())
    
    # Create batch task
    processing_tasks[batch_id] = {
        "status": "processing",
        "type": "batch",
        "total_files": len(files),
        "completed_files": 0,
        "files": {},
        "created_at": datetime.now().isoformat()
    }
    
    # Process files in background
    background_tasks.add_task(
        process_batch_files,
        batch_id, files, enable_translation, enable_speaker_id,
        enable_summary, target_language
    )
    
    return {
        "batch_id": batch_id,
        "status": "processing",
        "total_files": len(files),
        "message": "Batch processing started"
    }

async def process_batch_files(
    batch_id: str,
    files: List[UploadFile],
    enable_translation: bool,
    enable_speaker_id: bool,
    enable_summary: bool,
    target_language: str
):
    """Process batch files in background"""
    
    temp_dir = PROJECT_DIR / "temp"
    temp_dir.mkdir(exist_ok=True)
    
    try:
        from app import process_audio_file
        import librosa
        
        for i, file in enumerate(files):
            try:
                # Save temp file
                temp_file = temp_dir / f"{batch_id}_{i}_{file.filename}"
                
                with open(temp_file, "wb") as f:
                    shutil.copyfileobj(file.file, f)
                
                # Load and process audio
                audio_data, sample_rate = librosa.load(str(temp_file), sr=None)
                
                result = process_audio_file(
                    audio_processor,
                    audio_data, sample_rate, file.filename,
                    enable_translation, enable_speaker_id, enable_summary,
                    target_language
                )
                
                # Store file result
                processing_tasks[batch_id]["files"][file.filename] = {
                    "status": "completed",
                    "result": result
                }
                
                processing_tasks[batch_id]["completed_files"] += 1
                
                # Clean up temp file
                if temp_file.exists():
                    temp_file.unlink()
                    
            except Exception as e:
                logger.error(f"Error processing {file.filename}: {e}")
                processing_tasks[batch_id]["files"][file.filename] = {
                    "status": "error",
                    "error": str(e)
                }
        
        # Mark batch as completed
        processing_tasks[batch_id]["status"] = "completed"
        processing_tasks[batch_id]["completed_at"] = datetime.now().isoformat()
        
    except Exception as e:
        logger.error(f"Batch processing error: {e}")
        processing_tasks[batch_id]["status"] = "error"
        processing_tasks[batch_id]["error"] = str(e)

@app.get("/task/{task_id}")
async def get_task_status(task_id: str):
    """Get processing task status and results"""
    
    if task_id not in processing_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return processing_tasks[task_id]

@app.get("/tasks")
async def list_tasks():
    """List all processing tasks"""
    return {
        "tasks": list(processing_tasks.keys()),
        "total": len(processing_tasks)
    }

@app.delete("/task/{task_id}")
async def delete_task(task_id: str):
    """Delete a processing task"""
    
    if task_id not in processing_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    del processing_tasks[task_id]
    return {"message": "Task deleted successfully"}

@app.post("/transcribe-text")
async def transcribe_text_only(
    file: UploadFile = File(...),
    language: str = "auto"
):
    """Quick transcription endpoint (text only, no additional features)"""
    
    if not models or not audio_processor:
        raise HTTPException(status_code=503, detail="AI models not loaded")
    
    temp_dir = PROJECT_DIR / "temp"
    temp_dir.mkdir(exist_ok=True)
    
    task_id = str(uuid.uuid4())
    temp_file = temp_dir / f"{task_id}_{file.filename}"
    
    try:
        # Save file
        with open(temp_file, "wb") as f:
            shutil.copyfileobj(file.file, f)
        
        # Load audio
        import librosa
        audio_data, sample_rate = librosa.load(str(temp_file), sr=None)
        
        # Preprocess and transcribe
        processed_audio = audio_processor.preprocess_audio(audio_data, sample_rate)
        transcription = audio_processor.transcribe_audio(processed_audio)
        
        # Detect language
        detected_lang, confidence = audio_processor.detect_language(transcription)
        
        # Clean up
        if temp_file.exists():
            temp_file.unlink()
        
        return {
            "transcription": transcription,
            "language": detected_lang,
            "confidence": confidence,
            "duration": len(audio_data) / sample_rate
        }
        
    except Exception as e:
        if temp_file.exists():
            temp_file.unlink()
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

@app.post("/translate-text")
async def translate_text(
    text: str,
    target_language: str = "en",
    source_language: str = "auto"
):
    """Translate text to target language"""
    
    if not models or not audio_processor:
        raise HTTPException(status_code=503, detail="AI models not loaded")
    
    try:
        # Detect language if auto
        if source_language == "auto":
            detected_lang, confidence = audio_processor.detect_language(text)
        else:
            detected_lang = source_language
            confidence = 1.0
        
        # Translate if needed
        if detected_lang != target_language:
            translation = audio_processor.translate_text(text, target_language)
        else:
            translation = text
        
        return {
            "original_text": text,
            "translated_text": translation,
            "source_language": detected_lang,
            "target_language": target_language,
            "confidence": confidence
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation failed: {str(e)}")

@app.post("/summarize-text")
async def summarize_text(text: str, max_length: int = 150):
    """Summarize text"""
    
    if not models or not audio_processor:
        raise HTTPException(status_code=503, detail="AI models not loaded")
    
    try:
        summary = audio_processor.generate_summary(text)
        
        return {
            "original_text": text,
            "summary": summary,
            "original_length": len(text.split()),
            "summary_length": len(summary.split()) if summary else 0
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Summarization failed: {str(e)}")

# Real-time endpoints (placeholder for WebSocket implementation)
@app.get("/realtime/start")
async def start_realtime():
    """Start real-time processing session (placeholder)"""
    return {"message": "Real-time processing would be implemented via WebSockets"}

@app.get("/realtime/stop")
async def stop_realtime():
    """Stop real-time processing session (placeholder)"""
    return {"message": "Real-time processing stopped"}

def create_integration_guide():
    """Create integration guide for Next.js frontend"""
    
    guide_content = """
# Frontend Integration Guide

This API server provides REST endpoints to integrate Phoenix's audio intelligence capabilities with your Next.js frontend.

## Quick Setup

1. Start the API server:
   ```bash
   python frontend_integration.py
   ```
   Server will run at: http://localhost:8000

2. Update your Next.js frontend to use these endpoints:

## Example Usage in Next.js

```javascript
// Upload and process audio file
const uploadAudio = async (file, options = {}) => {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('enable_translation', options.enableTranslation || true);
  formData.append('enable_speaker_id', options.enableSpeakerId || true);
  formData.append('enable_summary', options.enableSummary || true);
  formData.append('target_language', options.targetLanguage || 'en');
  
  const response = await fetch('http://localhost:8000/upload', {
    method: 'POST',
    body: formData
  });
  
  return response.json();
};

// Quick transcription
const transcribeAudio = async (file) => {
  const formData = new FormData();
  formData.append('file', file);
  
  const response = await fetch('http://localhost:8000/transcribe-text', {
    method: 'POST',
    body: formData
  });
  
  return response.json();
};

// Translate text
const translateText = async (text, targetLanguage = 'en') => {
  const response = await fetch('http://localhost:8000/translate-text', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text: text,
      target_language: targetLanguage
    })
  });
  
  return response.json();
};
```

## API Endpoints

- `POST /upload` - Upload and fully process audio file
- `POST /batch-upload` - Process multiple files
- `POST /transcribe-text` - Quick transcription only
- `POST /translate-text` - Translate text
- `POST /summarize-text` - Summarize text
- `GET /task/{task_id}` - Get processing status
- `GET /config` - Get application configuration
- `GET /health` - Health check

## Error Handling

```javascript
const handleApiCall = async (apiFunction, ...args) => {
  try {
    const result = await apiFunction(...args);
    if (result.error) {
      throw new Error(result.error);
    }
    return result;
  } catch (error) {
    console.error('API Error:', error);
    // Handle error in UI
    return null;
  }
};
```

Visit http://localhost:8000/docs for interactive API documentation.
"""
    
    guide_file = PROJECT_DIR / "FRONTEND_INTEGRATION.md"
    with open(guide_file, 'w') as f:
        f.write(guide_content)
    
    logger.info(f"📚 Integration guide created: {guide_file}")

if __name__ == "__main__":
    # Create integration guide
    create_integration_guide()
    
    # Start server
    logger.info(f"🚀 Starting {PROJECT_NAME} API Server...")
    logger.info(f"📖 API Documentation: http://localhost:{APIConfig.PORT}/docs")
    logger.info(f"🔍 Health Check: http://localhost:{APIConfig.PORT}/health")
    
    uvicorn.run(
        "frontend_integration:app",
        host=APIConfig.HOST,
        port=APIConfig.PORT,
        reload=APIConfig.DEBUG,
        workers=1  # Use single worker for shared model state
    )
