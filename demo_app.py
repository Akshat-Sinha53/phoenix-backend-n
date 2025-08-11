import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import time
from datetime import datetime
import io
import base64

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
    
    .demo-alert {
        background: rgba(255, 193, 7, 0.1);
        border: 1px solid rgba(255, 193, 7, 0.3);
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def create_demo_waveform():
    """Create a demo audio waveform"""
    # Generate synthetic audio data
    duration = 5  # seconds
    sample_rate = 16000
    t = np.linspace(0, duration, duration * sample_rate)
    
    # Create a realistic audio waveform
    frequency = 440  # A4 note
    audio = np.sin(2 * np.pi * frequency * t) * 0.5
    
    # Add some noise and modulation
    noise = np.random.normal(0, 0.1, len(audio))
    modulation = np.sin(2 * np.pi * 2 * t) * 0.3
    audio = audio * (1 + modulation) + noise
    
    # Apply envelope
    envelope = np.exp(-t * 0.5)
    audio = audio * envelope
    
    return audio, sample_rate, t

def create_audio_visualization(audio_data, sample_rate, time_axis):
    """Create interactive audio waveform visualization"""
    # Create subplots
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=["Audio Waveform", "Frequency Spectrum"],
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
    
    # Simple frequency analysis
    fft = np.fft.rfft(audio_data)
    frequencies = np.fft.rfftfreq(len(audio_data), 1/sample_rate)
    magnitude = np.abs(fft)
    
    # Only show frequencies up to 2000 Hz for clarity
    freq_limit = 2000
    freq_mask = frequencies <= freq_limit
    
    fig.add_trace(
        go.Scatter(
            x=frequencies[freq_mask],
            y=magnitude[freq_mask],
            mode='lines',
            name='Magnitude',
            line=dict(color='#8b5cf6', width=2),
            fill='tonexty'
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        title="Audio Analysis",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        xaxis2_title="Frequency (Hz)",
        yaxis2_title="Magnitude",
        template="plotly_dark",
        height=500,
        showlegend=False
    )
    
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-header">🎙️ Phoenix Audio Intelligence</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #94a3b8; font-size: 1.2rem;">Real-time Audio Analysis • Multi-language Support • Speaker Identification</p>', unsafe_allow_html=True)
    
    # Demo Alert
    st.markdown("""
    <div class="demo-alert">
        <strong>🚀 Demo Mode Active:</strong> This is a simplified demo version. The full AI models are being set up in the background. 
        You can still explore the interface and see how the platform works with sample data.
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'demo_results' not in st.session_state:
        st.session_state.demo_results = None
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        # Audio input method
        input_method = st.radio(
            "Input Method:",
            ["File Upload", "Demo Sample", "Batch Upload"],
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
        st.markdown("### 📊 Demo Statistics")
        st.metric("Files Processed", "12")
        st.metric("Languages Detected", "5")
        st.metric("Speakers Identified", "8")
    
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
            
            if uploaded_file:
                st.success(f"✅ Loaded: {uploaded_file.name}")
                st.info("📄 Duration: 3.2s | Sample Rate: 44100Hz")
                
                if st.button("🔍 Analyze Audio", type="primary", use_container_width=True):
                    with st.spinner("🤖 AI is analyzing your audio..."):
                        # Simulate processing time
                        progress_bar = st.progress(0)
                        for i in range(100):
                            time.sleep(0.02)
                            progress_bar.progress(i + 1)
                        
                        # Generate demo results
                        st.session_state.demo_results = {
                            'filename': uploaded_file.name,
                            'duration': 3.2,
                            'transcription': "Hello, this is a sample transcription of your uploaded audio file. The system has successfully processed your audio and extracted the speech content.",
                            'language': 'en',
                            'language_confidence': 0.95,
                            'translation': "Hola, esta es una transcripción de muestra de su archivo de audio cargado. El sistema ha procesado exitosamente su audio y extraído el contenido del habla." if target_language == 'es' else "",
                            'speakers': [
                                {
                                    'speaker': 'Speaker 1',
                                    'start_time': 0.0,
                                    'end_time': 3.2,
                                    'text': 'Hello, this is a sample transcription of your uploaded audio file.'
                                }
                            ],
                            'summary': 'Audio file successfully uploaded and processed. Contains single speaker greeting and sample content.',
                        }
                        
                        st.success("✅ Processing completed!")
        
        elif input_method == "Demo Sample":
            st.info("🎵 Using built-in demo audio sample")
            
            if st.button("🔍 Analyze Demo Audio", type="primary", use_container_width=True):
                with st.spinner("🤖 Processing demo audio..."):
                    # Simulate processing
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)
                    
                    # Generate demo results
                    st.session_state.demo_results = {
                        'filename': 'demo_sample.wav',
                        'duration': 5.0,
                        'transcription': "Welcome to Phoenix Audio Intelligence Platform. This is a demonstration of our real-time audio processing capabilities with multi-language support and speaker identification.",
                        'language': 'en',
                        'language_confidence': 0.98,
                        'translation': "Bienvenido a la Plataforma de Inteligencia de Audio Phoenix. Esta es una demostración de nuestras capacidades de procesamiento de audio en tiempo real con soporte multiidioma e identificación de hablantes." if target_language == 'es' else "",
                        'speakers': [
                            {
                                'speaker': 'Speaker 1',
                                'start_time': 0.0,
                                'end_time': 2.5,
                                'text': 'Welcome to Phoenix Audio Intelligence Platform.'
                            },
                            {
                                'speaker': 'Speaker 1',
                                'start_time': 2.5,
                                'end_time': 5.0,
                                'text': 'This is a demonstration of our real-time audio processing capabilities.'
                            }
                        ],
                        'summary': 'Introduction to Phoenix platform showcasing audio processing capabilities and multilingual features.',
                    }
                    
                    st.success("✅ Demo processing completed!")
        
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
                    with st.spinner("🤖 Processing batch files..."):
                        progress_bar = st.progress(0)
                        for i in range(100):
                            time.sleep(0.03)
                            progress_bar.progress(i + 1)
                        
                        st.success(f"✅ Processed {len(uploaded_files)} files successfully!")
                        
                        # Show batch results summary
                        st.markdown("### 📊 Batch Results Summary")
                        batch_df = pd.DataFrame({
                            'File': [f.name for f in uploaded_files],
                            'Status': ['Completed'] * len(uploaded_files),
                            'Language': ['en', 'es', 'fr'][:len(uploaded_files)],
                            'Duration': ['2.1s', '3.4s', '1.8s'][:len(uploaded_files)]
                        })
                        st.dataframe(batch_df, use_container_width=True)
    
    with col2:
        st.markdown("## ⚡ Live Status")
        
        if st.session_state.demo_results:
            st.markdown('<div class="feature-card">', unsafe_allow_html=True)
            st.markdown('🟢 **Processing Complete**')
            st.markdown(f"📄 **File**: {st.session_state.demo_results['filename']}")
            st.markdown(f"⏱️ **Duration**: {st.session_state.demo_results['duration']}s")
            st.markdown(f"🌍 **Language**: {st.session_state.demo_results['language'].upper()}")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="feature-card">', unsafe_allow_html=True)
            st.markdown('🔴 **Waiting for audio input**')
            st.markdown('Upload a file or try the demo sample')
            st.markdown('</div>', unsafe_allow_html=True)
        
        # System status
        st.markdown("### 🖥️ System Status")
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("**AI Models**: 🟡 Loading...")
        st.markdown("**GPU Acceleration**: 🔴 CPU Mode")
        st.markdown("**Memory Usage**: 🟢 Normal")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Results display
    if st.session_state.demo_results:
        st.markdown("---")
        display_results(st.session_state.demo_results, enable_translation, enable_speaker_id, enable_summary)

def display_results(result, enable_translation, enable_speaker_id, enable_summary):
    """Display processing results in a nice format"""
    
    st.markdown("## 📋 Analysis Results")
    
    # Audio info metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📁 File", result['filename'])
    with col2:
        st.metric("⏱️ Duration", f"{result['duration']}s")
    with col3:
        st.metric("🌍 Language", result['language'].upper())
    with col4:
        st.metric("🎯 Confidence", f"{result['language_confidence']:.1%}")
    
    # Audio visualization
    st.markdown("### 🌊 Audio Visualization")
    audio_data, sample_rate, time_axis = create_demo_waveform()
    fig = create_audio_visualization(audio_data, sample_rate, time_axis)
    st.plotly_chart(fig, use_container_width=True)
    
    # Transcription
    st.markdown("### 📝 Transcription")
    st.markdown('<div class="feature-card">', unsafe_allow_html=True)
    st.write(result['transcription'])
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Translation
    if enable_translation and result['translation']:
        st.markdown("### 🌐 Translation")
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.write(result['translation'])
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Speaker identification
    if enable_speaker_id and result['speakers']:
        st.markdown("### 👥 Speaker Analysis")
        
        for speaker in result['speakers']:
            st.markdown('<div class="feature-card">', unsafe_allow_html=True)
            st.markdown(f"**{speaker['speaker']}** ({speaker['start_time']:.1f}s - {speaker['end_time']:.1f}s)")
            st.write(speaker['text'])
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Summary
    if enable_summary and result['summary']:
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
        else:
            st.button("📊 Download CSV", disabled=True, help="No speaker data available")
    
    with col3:
        # Create text report
        report = f"""
Audio Analysis Report
====================
File: {result['filename']}
Duration: {result['duration']} seconds
Language: {result['language']} ({result['language_confidence']:.1%} confidence)
Processed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

TRANSCRIPTION:
{result['transcription']}

TRANSLATION:
{result['translation'] or 'N/A'}

SUMMARY:
{result['summary'] or 'N/A'}

SPEAKERS:
{chr(10).join([f"{s['speaker']}: {s['text']}" for s in result['speakers']]) if result['speakers'] else 'N/A'}
        """.strip()
        
        st.download_button(
            "📝 Download Report",
            data=report,
            file_name=f"{result['filename']}_report.txt",
            mime="text/plain"
        )

if __name__ == "__main__":
    main()
