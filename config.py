"""
Configuration file for Phoenix Audio Intelligence Platform
Contains all settings, model configurations, and environment variables
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

# Base configuration
PROJECT_NAME = "Phoenix Audio Intelligence Platform"
PROJECT_VERSION = "1.0.0"
PROJECT_DESCRIPTION = "Real-time multilingual audio analysis with speaker identification"

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
TEMP_DIR = BASE_DIR / "temp"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, TEMP_DIR, LOGS_DIR]:
    directory.mkdir(exist_ok=True)

# Audio processing settings
class AudioConfig:
    SAMPLE_RATE = 16000  # Hz
    CHUNK_DURATION = 3.0  # seconds
    CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)
    SUPPORTED_FORMATS = ['wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm', 'aac']
    MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
    MAX_DURATION = 3600  # 1 hour
    NOISE_REDUCTION = True
    AUTO_GAIN_CONTROL = True

# Model configurations
class ModelConfig:
    # Speech-to-Text
    SPEECH_MODEL = "openai/whisper-base"
    SPEECH_MODEL_LARGE = "openai/whisper-large-v2"  # For better accuracy
    
    # Translation
    TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-mul-en"
    TRANSLATION_MODEL_MULTI = "facebook/m2m100_418M"  # Multi-language
    
    # Language Detection
    LANGUAGE_DETECTION_MODEL = "papluca/xlm-roberta-base-language-detection"
    
    # Summarization
    SUMMARIZATION_MODEL = "facebook/bart-large-cnn"
    SUMMARIZATION_MODEL_LONG = "philschmid/bart-large-cnn-samsum"  # For conversations
    
    # Speaker Diarization
    SPEAKER_MODEL = "pyannote/speaker-diarization-3.1"
    SPEAKER_EMBEDDING_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
    
    # Voice Activity Detection
    VAD_AGGRESSIVENESS = 2  # 0-3, higher = more aggressive
    
    # Model loading preferences
    USE_GPU = True
    HALF_PRECISION = True  # Use fp16 for faster inference
    MODEL_CACHE_DIR = MODELS_DIR

# Language support
class LanguageConfig:
    SUPPORTED_LANGUAGES = {
        'en': 'English',
        'es': 'Spanish', 
        'fr': 'French',
        'de': 'German',
        'it': 'Italian',
        'pt': 'Portuguese',
        'ru': 'Russian',
        'zh': 'Chinese',
        'ja': 'Japanese',
        'ko': 'Korean',
        'ar': 'Arabic',
        'hi': 'Hindi',
        'tr': 'Turkish',
        'pl': 'Polish',
        'nl': 'Dutch',
        'sv': 'Swedish',
        'da': 'Danish',
        'no': 'Norwegian',
        'fi': 'Finnish',
        'cs': 'Czech',
        'hu': 'Hungarian',
        'ro': 'Romanian',
        'bg': 'Bulgarian',
        'hr': 'Croatian',
        'sk': 'Slovak',
        'sl': 'Slovenian',
        'et': 'Estonian',
        'lv': 'Latvian',
        'lt': 'Lithuanian',
        'mt': 'Maltese',
        'ga': 'Irish',
        'cy': 'Welsh',
        'is': 'Icelandic',
        'mk': 'Macedonian',
        'sq': 'Albanian',
        'sr': 'Serbian',
        'bs': 'Bosnian',
        'me': 'Montenegrin',
        'eu': 'Basque',
        'ca': 'Catalan',
        'gl': 'Galician',
        'ast': 'Asturian',
    }
    
    DEFAULT_SOURCE_LANGUAGE = 'auto'  # Auto-detect
    DEFAULT_TARGET_LANGUAGE = 'en'
    
    # Language detection confidence threshold
    LANGUAGE_CONFIDENCE_THRESHOLD = 0.7

# Real-time processing settings
class RealTimeConfig:
    ENABLE_REAL_TIME = True
    BUFFER_SIZE = 30  # seconds
    PROCESSING_DELAY = 0.1  # seconds between processing chunks
    MAX_SILENCE_DURATION = 5.0  # seconds before considering end of speech
    SPEAKER_CHANGE_THRESHOLD = 0.5  # Threshold for speaker change detection
    
    # Threading
    MAX_PROCESSING_THREADS = 4
    THREAD_TIMEOUT = 30  # seconds
    
    # Queue settings
    MAX_QUEUE_SIZE = 100
    QUEUE_TIMEOUT = 1.0  # seconds

# UI Configuration
class UIConfig:
    # Streamlit settings
    PAGE_TITLE = "Phoenix - Audio Intelligence Platform"
    PAGE_ICON = "🎙️"
    LAYOUT = "wide"
    SIDEBAR_STATE = "expanded"
    
    # Theme colors (for custom CSS)
    PRIMARY_COLOR = "#3b82f6"
    SECONDARY_COLOR = "#8b5cf6"
    ACCENT_COLOR = "#ec4899"
    BACKGROUND_COLOR = "#0f172a"
    TEXT_COLOR = "#ffffff"
    
    # Animation settings
    ENABLE_ANIMATIONS = True
    ANIMATION_DURATION = 0.3
    
    # Chart settings
    WAVEFORM_HEIGHT = 400
    SPECTROGRAM_HEIGHT = 300
    MAX_WAVEFORM_POINTS = 10000  # Downsample for performance

# Export settings
class ExportConfig:
    SUPPORTED_FORMATS = ['json', 'csv', 'txt', 'srt', 'vtt']
    DEFAULT_FORMAT = 'json'
    INCLUDE_TIMESTAMPS = True
    INCLUDE_CONFIDENCE_SCORES = True
    INCLUDE_SPEAKER_INFO = True
    INCLUDE_LANGUAGE_INFO = True

# Security and privacy
class SecurityConfig:
    # File upload restrictions
    MAX_UPLOAD_SIZE = AudioConfig.MAX_FILE_SIZE
    ALLOWED_EXTENSIONS = AudioConfig.SUPPORTED_FORMATS
    
    # Data retention
    AUTO_DELETE_TEMP_FILES = True
    TEMP_FILE_RETENTION = 3600  # 1 hour in seconds
    
    # Privacy
    LOG_AUDIO_CONTENT = False
    LOG_TRANSCRIPTIONS = True
    ANONYMIZE_SPEAKERS = False

# Performance settings
class PerformanceConfig:
    # Model inference
    BATCH_SIZE = 1
    MAX_LENGTH = 30  # seconds for single inference
    
    # Memory management
    CLEAR_CACHE_INTERVAL = 300  # 5 minutes
    MAX_MEMORY_USAGE = 0.8  # 80% of available memory
    
    # Caching
    ENABLE_MODEL_CACHE = True
    ENABLE_RESULT_CACHE = True
    CACHE_TTL = 3600  # 1 hour
    
    # Optimization
    USE_TORCH_COMPILE = False  # Experimental
    ENABLE_MIXED_PRECISION = True

# Logging configuration
class LoggingConfig:
    LEVEL = "INFO"
    FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    FILE_PATH = LOGS_DIR / "phoenix.log"
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    BACKUP_COUNT = 5
    
    # What to log
    LOG_AUDIO_PROCESSING = True
    LOG_MODEL_LOADING = True
    LOG_ERRORS = True
    LOG_PERFORMANCE = True

# API configuration (for future REST API)
class APIConfig:
    HOST = "localhost"
    PORT = 8000
    DEBUG = False
    WORKERS = 4
    
    # Rate limiting
    ENABLE_RATE_LIMITING = True
    RATE_LIMIT = "100/hour"
    
    # Authentication
    REQUIRE_API_KEY = False
    API_KEY_LENGTH = 32

# Environment-specific settings
def get_environment():
    """Get current environment (development, production, testing)"""
    return os.getenv('PHOENIX_ENV', 'development')

def is_development():
    """Check if running in development mode"""
    return get_environment() == 'development'

def is_production():
    """Check if running in production mode"""
    return get_environment() == 'production'

# Environment variables
class EnvConfig:
    # Hugging Face
    HF_TOKEN = os.getenv('HUGGINGFACE_TOKEN', None)
    HF_CACHE_DIR = os.getenv('HF_HOME', str(MODELS_DIR))
    
    # OpenAI (optional, for advanced features)
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', None)
    
    # Google Cloud (optional, for translation)
    GOOGLE_CLOUD_PROJECT = os.getenv('GOOGLE_CLOUD_PROJECT', None)
    GOOGLE_APPLICATION_CREDENTIALS = os.getenv('GOOGLE_APPLICATION_CREDENTIALS', None)
    
    # Azure (optional, for speech services)
    AZURE_SPEECH_KEY = os.getenv('AZURE_SPEECH_KEY', None)
    AZURE_SPEECH_REGION = os.getenv('AZURE_SPEECH_REGION', None)
    
    # Custom settings
    PHOENIX_DEBUG = os.getenv('PHOENIX_DEBUG', 'false').lower() == 'true'
    PHOENIX_LOG_LEVEL = os.getenv('PHOENIX_LOG_LEVEL', 'INFO')

# Validation functions
def validate_config():
    """Validate configuration settings"""
    errors = []
    
    # Check required directories
    for directory in [DATA_DIR, MODELS_DIR, TEMP_DIR, LOGS_DIR]:
        if not directory.exists():
            errors.append(f"Directory does not exist: {directory}")
    
    # Check audio settings
    if AudioConfig.SAMPLE_RATE <= 0:
        errors.append("Sample rate must be positive")
    
    if AudioConfig.CHUNK_DURATION <= 0:
        errors.append("Chunk duration must be positive")
    
    # Check model settings
    if not ModelConfig.SPEECH_MODEL:
        errors.append("Speech model not specified")
    
    # Check language settings
    if LanguageConfig.DEFAULT_TARGET_LANGUAGE not in LanguageConfig.SUPPORTED_LANGUAGES:
        errors.append(f"Default target language not supported: {LanguageConfig.DEFAULT_TARGET_LANGUAGE}")
    
    if errors:
        raise ValueError(f"Configuration errors: {', '.join(errors)}")
    
    return True

# Configuration summary
def get_config_summary():
    """Get a summary of current configuration"""
    return {
        'project': {
            'name': PROJECT_NAME,
            'version': PROJECT_VERSION,
            'environment': get_environment()
        },
        'audio': {
            'sample_rate': AudioConfig.SAMPLE_RATE,
            'chunk_duration': AudioConfig.CHUNK_DURATION,
            'supported_formats': AudioConfig.SUPPORTED_FORMATS
        },
        'models': {
            'speech_model': ModelConfig.SPEECH_MODEL,
            'translation_model': ModelConfig.TRANSLATION_MODEL,
            'use_gpu': ModelConfig.USE_GPU
        },
        'languages': {
            'supported_count': len(LanguageConfig.SUPPORTED_LANGUAGES),
            'default_target': LanguageConfig.DEFAULT_TARGET_LANGUAGE
        },
        'real_time': {
            'enabled': RealTimeConfig.ENABLE_REAL_TIME,
            'buffer_size': RealTimeConfig.BUFFER_SIZE
        }
    }

if __name__ == "__main__":
    # Validate configuration when run directly
    try:
        validate_config()
        print("✅ Configuration validation passed")
        
        # Print configuration summary
        import json
        print("\n📋 Configuration Summary:")
        print(json.dumps(get_config_summary(), indent=2))
        
    except Exception as e:
        print(f"❌ Configuration validation failed: {e}")
        exit(1)
