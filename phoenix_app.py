import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import time
from datetime import datetime
import io
import tempfile
import os
import threading
import queue
from pathlib import Path

# Audio processing and AI
try:
    import librosa
    import soundfile as sf
    from transformers import pipeline
    import torch
    AI_AVAILABLE = True
except ImportError as e:
    AI_AVAILABLE = False
    st.error(f"AI libraries not available: {e}")

# Real-time audio recording
try:
    import pyaudio
    RECORDING_AVAILABLE = True
except ImportError:
    RECORDING_AVAILABLE = False
    st.warning("PyAudio not available. Real-time recording disabled.")

# Configure page
st.set_page_config(
    page_title="Phoenix - Audio Intelligence Platform",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme and animations
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
    }
    
    .main-header {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        animation: glow 2s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { filter: brightness(1); }
        to { filter: brightness(1.2); }
    }
    
    .feature-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        transition: all 0.3s ease;
    }
    
    .feature-card:hover {
        background: rgba(255, 255, 255, 0.1);
        border-color: rgba(59, 130, 246, 0.5);
        transform: translateY(-2px);
    }
    
    .recording-indicator {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .pulse {
        width: 20px;
        height: 20px;
        background-color: #ef4444;
        border-radius: 50%;
        animation: pulse 1s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.2); opacity: 0.7; }
        100% { transform: scale(1); opacity: 1; }
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_ai_models():
    """Load and cache AI models"""
    if not AI_AVAILABLE:
        return None
    
    models = {}
    
    try:
        with st.spinner("🤖 Loading AI models... This may take a few minutes on first run."):
            # Load speech recognition pipeline (using Whisper)
            st.info("Loading speech recognition model...")
            models['transcriber'] = pipeline(
                "automatic-speech-recognition",
                model="openai/whisper-base",  # Using base model for faster inference
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device=0 if torch.cuda.is_available() else -1
            )
            
            # Load language detection
            st.info("Loading language detection...")
            try:
                models['lang_detector'] = pipeline(
                    "text-classification",
                    model="papluca/xlm-roberta-base-language-detection"
                )
            except:
                st.warning("Language detection model not available, using simple detection")
                models['lang_detector'] = None
            
            # Load translation
            st.info("Loading translation model...")
            try:
                models['translator'] = pipeline(
                    "translation",
                    model="Helsinki-NLP/opus-mt-mul-en"
                )
            except:
                st.warning("Translation model not available")
                models['translator'] = None
            
            st.success("✅ AI models loaded successfully!")
            return models
            
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None

class RealTimeRecorder:
    def __init__(self, sample_rate=16000, chunk_size=1024):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.is_recording = False
        self.audio_buffer = []
        self.audio_queue = queue.Queue()
        
    def start_recording(self):
        """Start real-time audio recording"""
        if not RECORDING_AVAILABLE:
            st.error("PyAudio not available. Cannot start recording.")
            return False
        
        self.is_recording = True
        self.audio_buffer = []
        
        def record_audio():
            audio = pyaudio.PyAudio()
            try:
                stream = audio.open(
                    format=pyaudio.paFloat32,
                    channels=1,
                    rate=self.sample_rate,
                    input=True,
                    frames_per_buffer=self.chunk_size
                )
                
                while self.is_recording:
                    data = stream.read(self.chunk_size, exception_on_overflow=False)
                    audio_chunk = np.frombuffer(data, dtype=np.float32)
                    self.audio_buffer.extend(audio_chunk)
                    self.audio_queue.put(audio_chunk)
                    
            except Exception as e:
                st.error(f"Recording error: {e}")
            finally:
                if 'stream' in locals():
                    stream.stop_stream()
                    stream.close()
                audio.terminate()
        
        self.recording_thread = threading.Thread(target=record_audio, daemon=True)
        self.recording_thread.start()
        return True
    
    def stop_recording(self):
        """Stop recording and return audio data"""
        self.is_recording = False
        if hasattr(self, 'recording_thread'):
            self.recording_thread.join(timeout=2)
        
        audio_data = np.array(self.audio_buffer)
        return audio_data if len(audio_data) > 0 else None
    
    def get_audio_level(self):
        """Get current audio level for visualization"""
        if not self.audio_queue.empty():
            try:
                chunk = self.audio_queue.get_nowait()
                return np.sqrt(np.mean(chunk ** 2))
            except:
                pass
        return 0

def transcribe_audio(audio_data, sample_rate, models):
    """Transcribe audio using AI models"""
    if not models or 'transcriber' not in models:
        return "Transcription model not available"
    
    try:
        # Ensure audio is in the right format
        if len(audio_data.shape) > 1:
            audio_data = audio_data.mean(axis=1)  # Convert to mono
        
        # Transcribe using Whisper
        result = models['transcriber'](
            audio_data,
            return_timestamps=True
        )
        
        return result['text'] if 'text' in result else str(result)
        
    except Exception as e:
        st.error(f"Transcription error: {str(e)}")
        return f"Transcription failed: {str(e)}"

def detect_language(text, models):
    """Detect language of text"""
    if not models or not models.get('lang_detector') or not text.strip():
        return "en", 1.0
    
    try:
        result = models['lang_detector'](text)[0]
        return result['label'], result['score']
    except Exception as e:
        st.warning(f"Language detection error: {str(e)}")
        return "en", 1.0

def translate_text(text, target_lang, models):
    """Translate text to target language"""
    if not models or not models.get('translator') or not text.strip():
        return text
    
    try:
        # Simple translation approach
        if target_lang != "en":
            result = models['translator'](text)
            return result[0]['translation_text'] if result else text
        return text
    except Exception as e:
        st.warning(f"Translation error: {str(e)}")
        return text

def create_audio_visualization(audio_data, sample_rate, title="Audio Waveform"):
    """Create interactive audio waveform visualization"""
    if audio_data is None or len(audio_data) == 0:
        return None
    
    time_axis = np.linspace(0, len(audio_data) / sample_rate, len(audio_data))
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=["Waveform", "Spectrogram"],
        vertical_spacing=0.1
    )
    
    # Downsample for performance
    downsample_factor = max(1, len(audio_data) // 5000)
    audio_display = audio_data[::downsample_factor]
    time_display = time_axis[::downsample_factor]
    
    # Waveform
    fig.add_trace(
        go.Scatter(
            x=time_display,
            y=audio_display,
            mode='lines',
            name='Amplitude',
            line=dict(color='#3b82f6', width=1),
        ),
        row=1, col=1
    )
    
    # Simple spectrogram
    try:
        D = np.abs(librosa.stft(audio_data, hop_length=512))
        DB = librosa.amplitude_to_db(D, ref=np.max)
        
        fig.add_trace(
            go.Heatmap(
                z=DB[:50, ::10],  # Downsample for performance
                colorscale='Viridis',
                showscale=False,
                name='Spectrogram'
            ),
            row=2, col=1
        )
    except Exception as e:
        st.warning(f"Spectrogram generation failed: {e}")
    
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        template="plotly_dark",
        height=400,
        showlegend=False
    )
    
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-header">🎙️ Phoenix Audio Intelligence</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #94a3b8; font-size: 1.2rem;">Real-time Audio Analysis • Multi-language Support • Speaker Identification</p>', unsafe_allow_html=True)
    
    # Load AI models
    models = load_ai_models() if AI_AVAILABLE else None
    
    if not models:
        st.error("⚠️ AI models not available. Please check your installation.")
        st.info("Run: pip install torch transformers librosa soundfile")
        return
    
    # Initialize session state
    if 'recorder' not in st.session_state:
        st.session_state.recorder = RealTimeRecorder()
    if 'recording' not in st.session_state:
        st.session_state.recording = False
    if 'results' not in st.session_state:
        st.session_state.results = None
    if 'real_time_text' not in st.session_state:
        st.session_state.real_time_text = ""
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        # Audio input method
        input_method = st.radio(
            "Input Method:",
            ["File Upload", "Real-time Recording", "Batch Upload"],
            help="Choose how you want to provide audio"
        )
        
        st.markdown("---")
        
        # Processing options
        st.markdown("### 🎯 Processing Options")
        enable_translation = st.checkbox("Enable Translation", value=True)
        enable_language_detection = st.checkbox("Language Detection", value=True)
        
        # Language settings
        target_language = st.selectbox(
            "Translation Target:",
            ["en", "es", "fr", "de", "it", "pt"],
            index=0,
            help="Target language for translation"
        )
        
        st.markdown("---")
        st.markdown("### 📊 System Status")
        
        # System status
        ai_status = "🟢 Ready" if models else "🔴 Not Available"
        recording_status = "🟢 Available" if RECORDING_AVAILABLE else "🔴 Not Available"
        gpu_status = "🟢 CUDA" if torch.cuda.is_available() else "🟡 CPU"
        
        st.markdown(f"**AI Models**: {ai_status}")
        st.markdown(f"**Recording**: {recording_status}")
        st.markdown(f"**Compute**: {gpu_status}")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("## 📁 Audio Input")
        
        if input_method == "File Upload":
            uploaded_file = st.file_uploader(
                "Upload audio file",
                type=['wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm'],
                help="Supported formats: WAV, MP3, OGG, FLAC, M4A, WebM"
            )
            
            if uploaded_file is not None:
                try:
                    # Load audio file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        tmp_file_path = tmp_file.name
                    
                    # Process the file
                    audio_data, sample_rate = librosa.load(tmp_file_path, sr=16000)
                    duration = len(audio_data) / sample_rate
                    
                    st.success(f"✅ Loaded: {uploaded_file.name}")
                    st.info(f"📄 Duration: {duration:.1f}s | Sample Rate: {sample_rate}Hz")
                    
                    # Cleanup temp file
                    os.unlink(tmp_file_path)
                    
                    if st.button("🔍 Analyze Audio", type="primary", use_container_width=True):
                        with st.spinner("🤖 AI is analyzing your audio..."):
                            # Process audio
                            progress_bar = st.progress(0)
                            
                            # Transcription
                            progress_bar.progress(25)
                            transcription = transcribe_audio(audio_data, sample_rate, models)
                            
                            # Language detection
                            progress_bar.progress(50)
                            language, confidence = detect_language(transcription, models) if enable_language_detection else ("en", 1.0)
                            
                            # Translation
                            progress_bar.progress(75)
                            translation = translate_text(transcription, target_language, models) if enable_translation else ""
                            
                            progress_bar.progress(100)
                            
                            # Store results
                            st.session_state.results = {
                                'filename': uploaded_file.name,
                                'duration': duration,
                                'transcription': transcription,
                                'language': language,
                                'confidence': confidence,
                                'translation': translation,
                                'audio_data': audio_data,
                                'sample_rate': sample_rate
                            }
                            
                            st.success("✅ Processing completed!")
                
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")
        
        elif input_method == "Real-time Recording":
            st.markdown("### 🎙️ Live Audio Recording")
            
            if not RECORDING_AVAILABLE:
                st.error("❌ Real-time recording not available. PyAudio not installed.")
                st.info("Install PyAudio: pip install pyaudio")
            else:
                col_rec1, col_rec2, col_rec3 = st.columns([1, 1, 1])
                
                with col_rec1:
                    if not st.session_state.recording:
                        if st.button("🔴 Start Recording", type="primary", use_container_width=True):
                            if st.session_state.recorder.start_recording():
                                st.session_state.recording = True
                                st.session_state.real_time_text = ""
                                st.rerun()
                    else:
                        if st.button("⏹️ Stop Recording", type="secondary", use_container_width=True):
                            audio_data = st.session_state.recorder.stop_recording()
                            st.session_state.recording = False
                            
                            if audio_data is not None and len(audio_data) > 0:
                                with st.spinner("🤖 Processing recorded audio..."):
                                    # Process the recorded audio
                                    transcription = transcribe_audio(audio_data, 16000, models)
                                    language, confidence = detect_language(transcription, models) if enable_language_detection else ("en", 1.0)
                                    translation = translate_text(transcription, target_language, models) if enable_translation else ""
                                    
                                    # Store results
                                    st.session_state.results = {
                                        'filename': f'recording_{datetime.now().strftime("%H%M%S")}.wav',
                                        'duration': len(audio_data) / 16000,
                                        'transcription': transcription,
                                        'language': language,
                                        'confidence': confidence,
                                        'translation': translation,
                                        'audio_data': audio_data,
                                        'sample_rate': 16000
                                    }
                                    
                                    st.success("✅ Recording processed!")
                            else:
                                st.error("No audio recorded or recording failed.")
                            
                            st.rerun()
                
                with col_rec2:
                    if st.button("🗑️ Clear", disabled=st.session_state.recording):
                        st.session_state.results = None
                        st.session_state.real_time_text = ""
                        st.rerun()
                
                # Recording status
                if st.session_state.recording:
                    st.markdown("""
                    <div class="recording-indicator" style="padding: 1rem; background: rgba(239, 68, 68, 0.1); border-radius: 8px; margin: 1rem 0;">
                        <div class="pulse"></div>
                        <strong>🎙️ Recording in progress...</strong>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Real-time audio level visualization
                    audio_level = st.session_state.recorder.get_audio_level()
                    # Ensure progress value is between 0 and 1
                    progress_value = max(0.0, min(1.0, audio_level * 10))
                    st.progress(progress_value)
                    
                    # Auto-refresh for real-time updates
                    time.sleep(0.1)
                    st.rerun()
        
        elif input_method == "Batch Upload":
            uploaded_files = st.file_uploader(
                "Upload multiple audio files",
                type=['wav', 'mp3', 'ogg', 'flac', 'm4a'],
                accept_multiple_files=True,
                help="Process multiple files at once"
            )
            
            if uploaded_files:
                st.info(f"📊 {len(uploaded_files)} files selected for batch processing")
                
                if st.button("🚀 Process All Files", type="primary"):
                    batch_results = []
                    
                    progress_container = st.container()
                    
                    for i, file in enumerate(uploaded_files):
                        with progress_container:
                            st.write(f"Processing {i+1}/{len(uploaded_files)}: {file.name}")
                            progress = st.progress((i) / len(uploaded_files))
                        
                        try:
                            # Process each file
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                                tmp_file.write(file.read())
                                tmp_file_path = tmp_file.name
                            
                            audio_data, sample_rate = librosa.load(tmp_file_path, sr=16000)
                            transcription = transcribe_audio(audio_data, sample_rate, models)
                            language, confidence = detect_language(transcription, models) if enable_language_detection else ("en", 1.0)
                            translation = translate_text(transcription, target_language, models) if enable_translation else ""
                            
                            batch_results.append({
                                'filename': file.name,
                                'duration': len(audio_data) / sample_rate,
                                'transcription': transcription,
                                'language': language,
                                'confidence': confidence,
                                'translation': translation,
                                'status': 'Completed'
                            })
                            
                            os.unlink(tmp_file_path)
                            
                        except Exception as e:
                            batch_results.append({
                                'filename': file.name,
                                'status': f'Error: {str(e)}'
                            })
                    
                    progress.progress(1.0)
                    st.success(f"✅ Processed {len(uploaded_files)} files!")
                    
                    # Display batch results
                    st.markdown("### 📊 Batch Results")
                    for result in batch_results:
                        with st.expander(f"📄 {result['filename']} - {result.get('status', 'Unknown')}"):
                            if 'transcription' in result:
                                st.write("**Transcription:**", result['transcription'])
                                if result.get('translation'):
                                    st.write("**Translation:**", result['translation'])
                                st.write("**Language:**", result.get('language', 'Unknown'))
                                st.write("**Duration:**", f"{result.get('duration', 0):.1f}s")
    
    with col2:
        st.markdown("## ⚡ Live Status")
        
        if st.session_state.results:
            result = st.session_state.results
            st.markdown('<div class="feature-card">', unsafe_allow_html=True)
            st.markdown('🟢 **Processing Complete**')
            st.markdown(f"📄 **File**: {result['filename']}")
            st.markdown(f"⏱️ **Duration**: {result['duration']:.1f}s")
            st.markdown(f"🌍 **Language**: {result['language'].upper()}")
            if result.get('confidence'):
                st.markdown(f"🎯 **Confidence**: {result['confidence']:.1%}")
            st.markdown('</div>', unsafe_allow_html=True)
        elif st.session_state.recording:
            st.markdown('<div class="feature-card">', unsafe_allow_html=True)
            st.markdown('🔴 **Recording in Progress**')
            st.markdown('Speak into your microphone...')
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="feature-card">', unsafe_allow_html=True)
            st.markdown('🟡 **Ready for Input**')
            st.markdown('Upload a file or start recording')
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Results display
    if st.session_state.results:
        st.markdown("---")
        display_results(st.session_state.results, enable_translation)

def display_results(result, enable_translation):
    """Display processing results"""
    
    st.markdown("## 📋 Analysis Results")
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📁 File", result['filename'])
    with col2:
        st.metric("⏱️ Duration", f"{result['duration']:.1f}s")
    with col3:
        st.metric("🌍 Language", result['language'].upper())
    with col4:
        if result.get('confidence'):
            st.metric("🎯 Confidence", f"{result['confidence']:.1%}")
    
    # Audio visualization
    if 'audio_data' in result:
        st.markdown("### 🌊 Audio Visualization")
        fig = create_audio_visualization(
            result['audio_data'], 
            result['sample_rate'], 
            f"Analysis - {result['filename']}"
        )
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    
    # Transcription
    st.markdown("### 📝 Transcription")
    st.markdown('<div class="feature-card">', unsafe_allow_html=True)
    st.write(result['transcription'] or "No transcription available")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Translation
    if enable_translation and result.get('translation'):
        st.markdown("### 🌐 Translation")
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.write(result['translation'])
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Export options
    st.markdown("### 💾 Export Results")
    
    export_data = {
        'filename': result['filename'],
        'duration': result['duration'],
        'language': result['language'],
        'transcription': result['transcription'],
        'translation': result.get('translation', ''),
        'confidence': result.get('confidence', 0),
        'processed_at': datetime.now().isoformat()
    }
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.download_button(
            "📄 Download JSON",
            data=json.dumps(export_data, indent=2),
            file_name=f"{result['filename']}_analysis.json",
            mime="application/json"
        )
    
    with col2:
        # Create text report
        report = f"""
Audio Analysis Report
====================
File: {result['filename']}
Duration: {result['duration']:.1f} seconds
Language: {result['language']} ({result.get('confidence', 0):.1%} confidence)
Processed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

TRANSCRIPTION:
{result['transcription']}

TRANSLATION:
{result.get('translation') or 'N/A'}
        """.strip()
        
        st.download_button(
            "📝 Download Report",
            data=report,
            file_name=f"{result['filename']}_report.txt",
            mime="text/plain"
        )

if __name__ == "__main__":
    main()
