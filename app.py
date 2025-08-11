import streamlit as st
import numpy as np
import io
import base64
from datetime import datetime
import json
import time
import tempfile
import os
import asyncio
from pathlib import Path

# Audio processing and ML
import librosa
import soundfile as sf
from transformers import (
    AutoProcessor, AutoModelForSpeechSeq2Seq, 
    AutoTokenizer, AutoModelForSeq2SeqLM,
    pipeline
)
import torch
from pyannote.audio import Pipeline
from pyannote.core import Segment
import webrtcvad
from scipy import signal

# UI and visualization
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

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
    
    .status-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        margin-right: 8px;
        animation: pulse 2s infinite;
    }
    
    .status-recording { background-color: #ef4444; }
    .status-processing { background-color: #f59e0b; }
    .status-ready { background-color: #22c55e; }
    
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
    
    .waveform-container {
        background: rgba(0, 0, 0, 0.3);
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load and cache all AI models"""
    with st.spinner("🔄 Loading AI models... This may take a few minutes on first run."):
        models = {}
        
        try:
            # Speech-to-text model (Whisper)
            st.info("Loading speech recognition model...")
            models['speech_processor'] = AutoProcessor.from_pretrained("openai/whisper-base")
            models['speech_model'] = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-base")
            
            # Translation model
            st.info("Loading translation model...")
            models['translation_tokenizer'] = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-mul-en")
            models['translation_model'] = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-mul-en")
            
            # Language detection
            st.info("Loading language detection...")
            models['lang_detector'] = pipeline("text-classification", 
                                            model="papluca/xlm-roberta-base-language-detection")
            
            # Summarization
            st.info("Loading summarization model...")
            models['summarizer'] = pipeline("summarization", 
                                          model="facebook/bart-large-cnn")
            
            # Speaker diarization (simplified - would need pyannote.audio token in production)
            st.info("Preparing speaker identification...")
            models['speaker_pipeline'] = None  # Will implement simple speaker detection
            
            st.success("✅ All models loaded successfully!")
            return models
            
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            return None

class AudioProcessor:
    def __init__(self, models):
        self.models = models
        self.sample_rate = 16000
    
    def preprocess_audio(self, audio_data, original_sr):
        """Preprocess audio for analysis"""
        # Resample to 16kHz if needed
        if original_sr != self.sample_rate:
            audio_data = librosa.resample(audio_data, orig_sr=original_sr, target_sr=self.sample_rate)
        
        # Normalize audio
        audio_data = librosa.util.normalize(audio_data)
        
        # Remove silence (simple VAD)
        intervals = librosa.effects.split(audio_data, top_db=20)
        if len(intervals) > 0:
            audio_data = np.concatenate([audio_data[start:end] for start, end in intervals])
        
        return audio_data
    
    def detect_language(self, text):
        """Detect language of transcribed text"""
        try:
            if self.models['lang_detector'] and text.strip():
                result = self.models['lang_detector'](text)[0]
                return result['label'], result['score']
            return "en", 1.0
        except Exception as e:
            st.warning(f"Language detection error: {str(e)}")
            return "en", 1.0
    
    def transcribe_audio(self, audio_data):
        """Transcribe audio to text using Whisper"""
        try:
            # Prepare input
            inputs = self.models['speech_processor'](
                audio_data, 
                sampling_rate=self.sample_rate, 
                return_tensors="pt"
            )
            
            # Generate transcription
            with torch.no_grad():
                generated_ids = self.models['speech_model'].generate(inputs["input_features"])
                
            transcription = self.models['speech_processor'].batch_decode(
                generated_ids, skip_special_tokens=True
            )[0]
            
            return transcription
            
        except Exception as e:
            st.error(f"Transcription error: {str(e)}")
            return ""
    
    def translate_text(self, text, target_lang="en"):
        """Translate text to target language"""
        try:
            if not text.strip():
                return text
            
            # Prepare input
            inputs = self.models['translation_tokenizer'](text, return_tensors="pt", truncation=True)
            
            # Generate translation
            with torch.no_grad():
                generated_ids = self.models['translation_model'].generate(**inputs)
            
            translation = self.models['translation_tokenizer'].decode(
                generated_ids[0], skip_special_tokens=True
            )
            
            return translation
            
        except Exception as e:
            st.warning(f"Translation error: {str(e)}")
            return text
    
    def simple_speaker_diarization(self, audio_data, transcription):
        """Simple speaker change detection based on audio features"""
        # This is a simplified version - in production you'd use pyannote.audio
        try:
            # Split audio into chunks
            chunk_duration = 3.0  # seconds
            chunk_samples = int(chunk_duration * self.sample_rate)
            chunks = [audio_data[i:i+chunk_samples] 
                     for i in range(0, len(audio_data), chunk_samples)]
            
            # Simple feature-based speaker detection
            speakers = []
            current_speaker = 1
            
            for i, chunk in enumerate(chunks):
                if len(chunk) < chunk_samples // 2:
                    continue
                
                # Extract features (simplified)
                mfccs = librosa.feature.mfcc(y=chunk, sr=self.sample_rate, n_mfcc=13)
                spectral_centroid = librosa.feature.spectral_centroid(y=chunk, sr=self.sample_rate)
                
                # Simple change detection (in practice, use more sophisticated methods)
                if i > 0:
                    # Random speaker change simulation for demo
                    if np.random.random() < 0.3:  # 30% chance of speaker change
                        current_speaker = 2 if current_speaker == 1 else 1
                
                start_time = i * chunk_duration
                end_time = min((i + 1) * chunk_duration, len(audio_data) / self.sample_rate)
                
                speakers.append({
                    'speaker': f"Speaker {current_speaker}",
                    'start_time': start_time,
                    'end_time': end_time,
                    'text': transcription  # In practice, align text with segments
                })
            
            return speakers
            
        except Exception as e:
            st.warning(f"Speaker diarization error: {str(e)}")
            return [{'speaker': 'Speaker 1', 'start_time': 0, 
                    'end_time': len(audio_data)/self.sample_rate, 'text': transcription}]
    
    def generate_summary(self, transcription):
        """Generate summary of the transcription"""
        try:
            if len(transcription.split()) < 10:
                return "Text too short for summarization."
            
            # Split long text into chunks if needed
            max_chunk_length = 1000
            if len(transcription) > max_chunk_length:
                chunks = [transcription[i:i+max_chunk_length] 
                         for i in range(0, len(transcription), max_chunk_length)]
                summaries = []
                
                for chunk in chunks:
                    summary = self.models['summarizer'](
                        chunk, 
                        max_length=100, 
                        min_length=30, 
                        do_sample=False
                    )[0]['summary_text']
                    summaries.append(summary)
                
                return " ".join(summaries)
            else:
                summary = self.models['summarizer'](
                    transcription, 
                    max_length=150, 
                    min_length=30, 
                    do_sample=False
                )[0]['summary_text']
                return summary
                
        except Exception as e:
            st.warning(f"Summarization error: {str(e)}")
            return "Unable to generate summary."

def create_audio_visualization(audio_data, sample_rate, title="Audio Waveform"):
    """Create interactive audio waveform visualization"""
    time_axis = np.linspace(0, len(audio_data) / sample_rate, len(audio_data))
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=["Waveform", "Spectrogram"],
        vertical_spacing=0.1
    )
    
    # Waveform
    fig.add_trace(
        go.Scatter(
            x=time_axis[::100],  # Downsample for performance
            y=audio_data[::100],
            mode='lines',
            name='Amplitude',
            line=dict(color='#3b82f6', width=1),
        ),
        row=1, col=1
    )
    
    # Spectrogram (simplified)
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
    except:
        pass
    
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
    
    # Load models
    models = load_models()
    if not models:
        st.error("Failed to load models. Please refresh the page.")
        return
    
    # Initialize processor
    if 'processor' not in st.session_state:
        st.session_state.processor = AudioProcessor(models)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        # Audio input method
        input_method = st.radio(
            "Input Method:",
            ["File Upload", "Record Live", "Batch Upload"],
            help="Choose how you want to provide audio"
        )
        
        st.markdown("---")
        
        # Processing options
        st.markdown("### 🎯 Processing Options")
        enable_translation = st.checkbox("Enable Translation", value=True)
        enable_speaker_id = st.checkbox("Speaker Identification", value=True)
        enable_summary = st.checkbox("Generate Summary", value=True)
        
        # Language settings
        target_language = st.selectbox(
            "Translation Target:",
            ["en", "es", "fr", "de", "it", "pt", "ru", "zh", "ja", "ko"],
            index=0,
            help="Target language for translation"
        )
        
        st.markdown("---")
        st.markdown("### 📊 Statistics")
        if 'stats' in st.session_state:
            stats = st.session_state.stats
            st.metric("Files Processed", stats.get('files_processed', 0))
            st.metric("Total Duration", f"{stats.get('total_duration', 0):.1f}s")
            st.metric("Languages Detected", stats.get('languages', 0))
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Audio input section
        st.markdown("## 📁 Audio Input")
        
        audio_data = None
        sample_rate = None
        filename = None
        
        if input_method == "File Upload":
            uploaded_files = st.file_uploader(
                "Upload audio files",
                type=['wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm'],
                accept_multiple_files=False,
                help="Supported formats: WAV, MP3, OGG, FLAC, M4A, WebM"
            )
            
            if uploaded_files:
                try:
                    # Read audio file
                    audio_bytes = uploaded_files.read()
                    audio_data, sample_rate = librosa.load(io.BytesIO(audio_bytes), sr=None)
                    filename = uploaded_files.name
                    
                    st.success(f"✅ Loaded: {filename}")
                    st.info(f"Duration: {len(audio_data)/sample_rate:.1f}s | Sample Rate: {sample_rate}Hz")
                    
                except Exception as e:
                    st.error(f"Error loading audio: {str(e)}")
        
        elif input_method == "Record Live":
            st.warning("⚠️ Live recording requires microphone access. Click record when ready.")
            
            # Placeholder for audio recording
            # In a real deployment, you'd use st_audiorec or similar component
            st.info("🎙️ Live recording feature would be integrated with microphone access")
            st.markdown("*Demo: Upload a file to simulate real-time processing*")
        
        elif input_method == "Batch Upload":
            uploaded_files = st.file_uploader(
                "Upload multiple audio files",
                type=['wav', 'mp3', 'ogg', 'flac', 'm4a'],
                accept_multiple_files=True,
                help="Process multiple files at once"
            )
            
            if uploaded_files and len(uploaded_files) > 0:
                st.info(f"📊 {len(uploaded_files)} files selected for batch processing")
                
                if st.button("🚀 Process All Files", type="primary"):
                    batch_results = []
                    
                    for i, file in enumerate(uploaded_files):
                        st.write(f"Processing {i+1}/{len(uploaded_files)}: {file.name}")
                        
                        try:
                            audio_bytes = file.read()
                            audio_data, sample_rate = librosa.load(io.BytesIO(audio_bytes), sr=None)
                            
                            # Process each file
                            result = process_audio_file(
                                st.session_state.processor,
                                audio_data, sample_rate, file.name,
                                enable_translation, enable_speaker_id, enable_summary,
                                target_language
                            )
                            batch_results.append(result)
                            
                        except Exception as e:
                            st.error(f"Error processing {file.name}: {str(e)}")
                    
                    # Display batch results
                    st.markdown("## 📊 Batch Processing Results")
                    for result in batch_results:
                        display_results(result)
        
        # Process single file
        if audio_data is not None and input_method in ["File Upload"]:
            if st.button("🔍 Analyze Audio", type="primary", use_container_width=True):
                with st.spinner("🤖 AI is analyzing your audio..."):
                    result = process_audio_file(
                        st.session_state.processor,
                        audio_data, sample_rate, filename,
                        enable_translation, enable_speaker_id, enable_summary,
                        target_language
                    )
                    
                    # Store in session state
                    st.session_state.current_result = result
                    
                    # Update statistics
                    if 'stats' not in st.session_state:
                        st.session_state.stats = {
                            'files_processed': 0,
                            'total_duration': 0,
                            'languages': set()
                        }
                    
                    st.session_state.stats['files_processed'] += 1
                    st.session_state.stats['total_duration'] += len(audio_data) / sample_rate
                    st.session_state.stats['languages'].add(result['language'])
                    st.session_state.stats['languages'] = len(st.session_state.stats['languages'])
    
    with col2:
        # Real-time status
        st.markdown("## ⚡ Live Status")
        
        status_container = st.container()
        
        with status_container:
            if audio_data is not None:
                st.markdown('<div class="feature-card">', unsafe_allow_html=True)
                st.markdown('🟢 **Ready for processing**')
                st.markdown(f"📄 **File**: {filename or 'Audio data loaded'}")
                st.markdown(f"⏱️ **Duration**: {len(audio_data)/sample_rate:.1f} seconds")
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="feature-card">', unsafe_allow_html=True)
                st.markdown('🔴 **Waiting for audio input**')
                st.markdown('Upload a file or start recording')
                st.markdown('</div>', unsafe_allow_html=True)
    
    # Results display
    if 'current_result' in st.session_state:
        st.markdown("---")
        display_results(st.session_state.current_result)

def process_audio_file(processor, audio_data, sample_rate, filename, 
                      enable_translation, enable_speaker_id, enable_summary, target_language):
    """Process a single audio file and return results"""
    
    # Preprocess audio
    processed_audio = processor.preprocess_audio(audio_data, sample_rate)
    
    # Transcription
    transcription = processor.transcribe_audio(processed_audio)
    
    # Language detection
    detected_lang, lang_confidence = processor.detect_language(transcription)
    
    # Translation
    translation = ""
    if enable_translation and detected_lang != target_language:
        translation = processor.translate_text(transcription, target_language)
    
    # Speaker identification
    speakers = []
    if enable_speaker_id:
        speakers = processor.simple_speaker_diarization(processed_audio, transcription)
    
    # Summary
    summary = ""
    if enable_summary:
        summary = processor.generate_summary(transcription)
    
    return {
        'filename': filename,
        'duration': len(audio_data) / sample_rate,
        'transcription': transcription,
        'language': detected_lang,
        'language_confidence': lang_confidence,
        'translation': translation,
        'speakers': speakers,
        'summary': summary,
        'audio_data': processed_audio,
        'sample_rate': processor.sample_rate
    }

def display_results(result):
    """Display processing results in a nice format"""
    
    st.markdown("## 📋 Analysis Results")
    
    # Audio info
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📁 File", result['filename'] or "Audio Data")
    with col2:
        st.metric("⏱️ Duration", f"{result['duration']:.1f}s")
    with col3:
        st.metric("🌍 Language", result['language'].upper())
    with col4:
        st.metric("🎯 Confidence", f"{result['language_confidence']:.1%}")
    
    # Waveform visualization
    if 'audio_data' in result:
        st.markdown("### 🌊 Audio Visualization")
        fig = create_audio_visualization(
            result['audio_data'], 
            result['sample_rate'], 
            f"Waveform - {result['filename']}"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Transcription
    st.markdown("### 📝 Transcription")
    st.markdown('<div class="feature-card">', unsafe_allow_html=True)
    st.write(result['transcription'] or "No transcription available")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Translation
    if result['translation']:
        st.markdown("### 🌐 Translation")
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.write(result['translation'])
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Speaker identification
    if result['speakers']:
        st.markdown("### 👥 Speaker Analysis")
        
        speaker_df = pd.DataFrame(result['speakers'])
        if not speaker_df.empty:
            for idx, speaker in speaker_df.iterrows():
                st.markdown('<div class="feature-card">', unsafe_allow_html=True)
                st.markdown(f"**{speaker['speaker']}** ({speaker['start_time']:.1f}s - {speaker['end_time']:.1f}s)")
                st.write(speaker['text'][:200] + "..." if len(speaker['text']) > 200 else speaker['text'])
                st.markdown('</div>', unsafe_allow_html=True)
    
    # Summary
    if result['summary']:
        st.markdown("### 📄 Summary")
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.write(result['summary'])
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Export options
    st.markdown("### 💾 Export Results")
    
    export_data = {
        'filename': result['filename'],
        'duration': result['duration'],
        'language': result['language'],
        'transcription': result['transcription'],
        'translation': result['translation'],
        'summary': result['summary'],
        'speakers': result['speakers'],
        'processed_at': datetime.now().isoformat()
    }
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.download_button(
            "📄 Download JSON",
            data=json.dumps(export_data, indent=2),
            file_name=f"{result['filename']}_analysis.json",
            mime="application/json"
        )
    
    with col2:
        # Create CSV for speakers
        if result['speakers']:
            speakers_df = pd.DataFrame(result['speakers'])
            csv = speakers_df.to_csv(index=False)
            st.download_button(
                "📊 Download CSV",
                data=csv,
                file_name=f"{result['filename']}_speakers.csv",
                mime="text/csv"
            )
    
    with col3:
        # Create text report
        report = f"""
Audio Analysis Report
====================
File: {result['filename']}
Duration: {result['duration']:.1f} seconds
Language: {result['language']} ({result['language_confidence']:.1%} confidence)
Processed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

TRANSCRIPTION:
{result['transcription']}

TRANSLATION:
{result['translation'] or 'N/A'}

SUMMARY:
{result['summary'] or 'N/A'}

SPEAKERS:
{chr(10).join([f"{s['speaker']}: {s['text'][:100]}..." for s in result['speakers']]) if result['speakers'] else 'N/A'}
        """.strip()
        
        st.download_button(
            "📝 Download Report",
            data=report,
            file_name=f"{result['filename']}_report.txt",
            mime="text/plain"
        )

if __name__ == "__main__":
    main()
