# 🎙️ Phoenix Audio Intelligence Platform

**Real-time Language-Agnostic Audio Intelligence System** designed for speed, accuracy, and actionable insights.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🌟 Overview

Phoenix transforms any audio input—whether live through a microphone or from uploaded files—into structured, multilingual insights in seconds. Built with state-of-the-art AI models from Hugging Face, it provides comprehensive audio analysis including transcription, translation, speaker identification, and intelligent summarization.

### ✨ Key Features

- **🎵 Dual Input Modes** - Real-time microphone recording and file upload support
- **📁 Batch Processing** - Handle multiple audio files simultaneously  
- **🎧 Multi-format Support** - WAV, MP3, OGG, FLAC, M4A, WebM, AAC
- **🗣️ Real-time Transcription** - Live transcription in 100+ languages with auto-detection
- **🌍 Intelligent Translation** - Automatic translation while preserving speaker context
- **👥 Speaker Identification** - Advanced speaker segmentation and diarization
- **📊 Smart Summarization** - AI-powered conversation summaries with key insights
- **🎨 Beautiful Interface** - Modern dark theme with smooth animations and visualizations
- **⚡ High Performance** - Optimized for real-time processing with GPU acceleration
- **💾 Multiple Export Formats** - JSON, CSV, TXT, SRT, VTT formats supported

## 🚀 Quick Start

### Prerequisites

- **Python 3.8+** (3.9+ recommended)
- **4GB+ RAM** (8GB+ for optimal performance)
- **GPU with CUDA support** (optional but recommended)
- **FFmpeg** (for audio format support)

### Installation

1. **Clone or download the project:**
   ```bash
   # If using git
   git clone <repository-url>
   cd phoenix_complete
   
   # Or download and extract the ZIP file
   ```

2. **Run the automated setup:**
   ```bash
   python setup.py
   ```
   
   The setup script will:
   - Check system requirements
   - Create a virtual environment
   - Install all dependencies
   - Download required AI models
   - Create launcher scripts
   - Validate the installation

3. **Start Phoenix:**
   ```bash
   # Option 1: Use the launcher script
   # Windows: Double-click start_phoenix.bat
   # Linux/Mac: ./start_phoenix.sh
   
   # Option 2: Manual start
   streamlit run app.py
   ```

4. **Access the application:**
   Open your web browser and navigate to `http://localhost:8501`

### Alternative Setup Options

```bash
# Quick setup (no models download, no virtual environment)
python setup.py --quick

# Skip virtual environment creation
python setup.py --no-venv

# Skip model downloads (models will be downloaded on first use)
python setup.py --no-models

# Force recreate virtual environment
python setup.py --force-venv
```

## 📖 Usage Guide

### File Upload Mode

1. **Select "File Upload"** in the sidebar
2. **Choose your audio file** (supports WAV, MP3, OGG, FLAC, M4A, WebM, AAC)
3. **Configure processing options:**
   - Enable/disable translation
   - Enable/disable speaker identification
   - Enable/disable summarization
   - Select target language for translation
4. **Click "🔍 Analyze Audio"** to start processing
5. **View results** including waveform visualization, transcription, translation, speaker analysis, and summary
6. **Export results** in JSON, CSV, or TXT format

### Batch Processing Mode

1. **Select "Batch Upload"** in the sidebar
2. **Upload multiple audio files**
3. **Configure processing options** (applies to all files)
4. **Click "🚀 Process All Files"**
5. **Review batch results** for all processed files

### Real-time Recording Mode

1. **Select "Record Live"** in the sidebar
2. **Grant microphone permissions** when prompted
3. **Click the record button** to start live transcription
4. **View real-time results** as you speak
5. **Stop recording** to generate final summary and export options

## 🏗️ Architecture

### Core Components

- **`app.py`** - Main Streamlit application with UI and processing logic
- **`realtime_processor.py`** - Real-time audio processing and streaming
- **`config.py`** - Comprehensive configuration management
- **`setup.py`** - Automated installation and setup script

### AI Models Used

- **Speech Recognition**: OpenAI Whisper (Base/Large)
- **Translation**: Helsinki-NLP Opus-MT, Facebook M2M100
- **Language Detection**: XLM-RoBERTa Language Detection
- **Summarization**: Facebook BART-Large-CNN
- **Speaker Diarization**: pyannote.audio (configurable)

### Technology Stack

- **Frontend**: Streamlit with custom CSS/JavaScript
- **ML Framework**: PyTorch, Transformers (Hugging Face)
- **Audio Processing**: librosa, soundfile, pyaudio
- **Visualization**: Plotly, custom waveform displays
- **Real-time Processing**: Threading, asyncio, WebRTC VAD

## ⚙️ Configuration

### Environment Variables

Create a `.env` file (automatically created by setup) to customize:

```bash
# Environment
PHOENIX_ENV=development
PHOENIX_DEBUG=true

# Hugging Face (for private models)
HUGGINGFACE_TOKEN=your_token_here

# OpenAI (for advanced features)
OPENAI_API_KEY=your_api_key_here

# Model cache directory
HF_HOME=./models
```

### Advanced Configuration

Edit `config.py` to customize:

- **Audio settings** (sample rate, formats, quality)
- **Model configurations** (model selection, performance settings)
- **Language support** (add/remove languages)
- **UI customization** (themes, animations)
- **Processing parameters** (chunk sizes, thresholds)

## 📊 Features Deep Dive

### Real-time Transcription
- **Live audio processing** with minimal latency
- **Automatic language detection** from 100+ supported languages
- **Mixed-language support** - detects language changes within conversations
- **Voice activity detection** to optimize processing

### Speaker Identification
- **Automatic speaker segmentation** using audio features
- **Speaker change detection** with configurable sensitivity
- **Timeline visualization** showing speaker transitions
- **Export speaker-segmented transcripts**

### Intelligent Translation
- **Context-aware translation** preserving speaker information
- **Multi-language support** with automatic source language detection
- **Quality confidence scores** for translation accuracy
- **Batch translation** for multiple language pairs

### Smart Summarization
- **AI-powered summaries** highlighting key conversation points
- **Configurable summary length** and detail level
- **Context preservation** maintaining important details
- **Export summaries** in multiple formats

## 📁 Project Structure

```
phoenix_complete/
├── app.py                    # Main Streamlit application
├── realtime_processor.py     # Real-time audio processing
├── config.py                 # Configuration management
├── setup.py                  # Installation script
├── requirements.txt          # Python dependencies
├── README.md                 # This documentation
├── .env                      # Environment variables (created by setup)
├── data/                     # User data and uploads
├── models/                   # Cached AI models
├── temp/                     # Temporary processing files
├── logs/                     # Application logs
├── exports/                  # Exported results
└── venv/                     # Virtual environment (created by setup)
```

## 🔧 Troubleshooting

### Common Issues

**1. "Models not loading" or "Out of memory"**
- Reduce model sizes in `config.py` (use base models instead of large)
- Ensure sufficient RAM (8GB+ recommended)
- Enable GPU acceleration if available

**2. "Audio format not supported"**
- Install FFmpeg: `sudo apt-get install ffmpeg` (Linux) or download from https://ffmpeg.org
- Check supported formats in `config.py`

**3. "Real-time recording not working"**
- Grant microphone permissions in browser
- Install PyAudio: `pip install pyaudio`
- Check audio device availability

**4. "Slow processing"**
- Enable GPU acceleration (install CUDA-compatible PyTorch)
- Reduce audio quality/length for faster processing
- Use smaller models for real-time applications

**5. "Package installation failures"**
- Update pip: `python -m pip install --upgrade pip`
- Use virtual environment (recommended)
- Install Visual Studio Build Tools (Windows)

### Getting Help

1. **Check the setup log** (`setup.log`) for detailed error information
2. **Run diagnostics**: `python config.py` to test configuration
3. **Verify installation**: Check all imports work correctly
4. **Review logs** in the `logs/` directory for runtime issues

## 🎯 Performance Optimization

### For Real-time Processing
- Use GPU acceleration (CUDA)
- Reduce chunk duration for lower latency
- Disable unnecessary features (translation, summarization)
- Use smaller, faster models

### For Batch Processing
- Enable larger models for better accuracy
- Process multiple files in parallel
- Use SSD storage for model caching
- Allocate sufficient RAM for model loading

### Model Selection
```python
# In config.py, choose models based on your needs:

# For speed (real-time):
SPEECH_MODEL = "openai/whisper-base"
SUMMARIZATION_MODEL = "facebook/bart-base"

# For accuracy (batch processing):
SPEECH_MODEL = "openai/whisper-large-v2"
SUMMARIZATION_MODEL = "facebook/bart-large-cnn"
```

## 🤝 Contributing

We welcome contributions! Areas for improvement:

- **Additional language support**
- **Advanced speaker diarization models**
- **Mobile/web recording integration**
- **Cloud deployment configurations**
- **Additional export formats**
- **Performance optimizations**

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Hugging Face** for the amazing Transformers library and pre-trained models
- **OpenAI** for the Whisper speech recognition models
- **Streamlit** for the excellent web app framework
- **PyTorch** community for the deep learning framework
- **librosa** team for audio processing capabilities

## 🔮 Future Roadmap

- **Real-time collaboration** features
- **Cloud deployment** templates (AWS, GCP, Azure)
- **REST API** for programmatic access
- **Mobile app** integration
- **Advanced analytics** and insights dashboard
- **Custom model training** capabilities
- **Enterprise authentication** and security features

---

**Built with ❤️ by the Phoenix Team**

For questions, suggestions, or support, please create an issue in the project repository.
