"""
Real-time Audio Processing Module for Phoenix Audio Intelligence Platform
Handles live audio streaming, real-time transcription, and speaker identification
"""

import asyncio
import numpy as np
import threading
import queue
from datetime import datetime, timedelta
import json
import logging
from typing import Optional, Callable, Dict, List, Any
import time

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    print("PyAudio not available. Live recording features will be disabled.")

import torch
import librosa
from collections import deque
import webrtcvad

class RealTimeAudioProcessor:
    """
    Handles real-time audio processing with continuous transcription,
    speaker identification, and language detection.
    """
    
    def __init__(self, models, sample_rate=16000, chunk_duration=3.0):
        self.models = models
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_size = int(sample_rate * chunk_duration)
        
        # Audio buffers
        self.audio_buffer = deque(maxlen=int(sample_rate * 30))  # 30 seconds max
        self.processing_queue = queue.Queue()
        
        # Processing state
        self.is_recording = False
        self.is_processing = False
        self.current_session_id = None
        
        # Results storage
        self.transcription_history = []
        self.speaker_history = []
        self.language_history = []
        
        # Callbacks for real-time updates
        self.on_transcription = None
        self.on_speaker_change = None
        self.on_language_detected = None
        self.on_audio_level = None
        
        # VAD (Voice Activity Detection)
        self.vad = webrtcvad.Vad(2)  # Aggressiveness level 0-3
        
        # Threading
        self.processing_thread = None
        self.audio_thread = None
        
        # Current state
        self.current_speaker = "Speaker 1"
        self.current_language = "en"
        self.silence_duration = 0
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def start_recording(self, device_index: Optional[int] = None) -> bool:
        """Start real-time audio recording"""
        if not PYAUDIO_AVAILABLE:
            self.logger.error("PyAudio not available for recording")
            return False
        
        if self.is_recording:
            self.logger.warning("Already recording")
            return False
        
        try:
            self.current_session_id = datetime.now().isoformat()
            self.is_recording = True
            
            # Start audio recording thread
            self.audio_thread = threading.Thread(
                target=self._audio_recording_loop,
                args=(device_index,),
                daemon=True
            )
            self.audio_thread.start()
            
            # Start processing thread
            self.processing_thread = threading.Thread(
                target=self._processing_loop,
                daemon=True
            )
            self.processing_thread.start()
            
            self.logger.info(f"Started recording session: {self.current_session_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start recording: {str(e)}")
            self.is_recording = False
            return False
    
    def stop_recording(self) -> Dict[str, Any]:
        """Stop recording and return session summary"""
        if not self.is_recording:
            return {"error": "Not currently recording"}
        
        self.is_recording = False
        self.is_processing = False
        
        # Wait for threads to finish
        if self.audio_thread and self.audio_thread.is_alive():
            self.audio_thread.join(timeout=5)
        
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=5)
        
        # Generate session summary
        session_summary = {
            "session_id": self.current_session_id,
            "duration": len(self.transcription_history) * self.chunk_duration,
            "transcription_segments": len(self.transcription_history),
            "speakers_detected": len(set(s["speaker"] for s in self.speaker_history)),
            "languages_detected": len(set(l["language"] for l in self.language_history)),
            "full_transcription": self._compile_full_transcription(),
            "speaker_timeline": self.speaker_history,
            "language_timeline": self.language_history,
            "ended_at": datetime.now().isoformat()
        }
        
        # Clear history
        self._clear_session_data()
        
        self.logger.info(f"Ended recording session: {self.current_session_id}")
        return session_summary
    
    def _audio_recording_loop(self, device_index: Optional[int]):
        """Audio recording loop - runs in separate thread"""
        if not PYAUDIO_AVAILABLE:
            return
        
        # Audio configuration
        FORMAT = pyaudio.paInt16
        CHANNELS = 1
        CHUNK = 1024
        
        audio = pyaudio.PyAudio()
        
        try:
            stream = audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=self.sample_rate,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=CHUNK
            )
            
            self.logger.info("Audio recording started")
            
            while self.is_recording:
                try:
                    # Read audio data
                    data = stream.read(CHUNK, exception_on_overflow=False)
                    
                    # Convert to numpy array
                    audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                    
                    # Add to buffer
                    self.audio_buffer.extend(audio_chunk)
                    
                    # Calculate audio level for visualization
                    audio_level = np.sqrt(np.mean(audio_chunk ** 2))
                    if self.on_audio_level:
                        self.on_audio_level(audio_level)
                    
                    # Check if we have enough audio for processing
                    if len(self.audio_buffer) >= self.chunk_size:
                        # Extract chunk for processing
                        chunk_data = np.array(list(self.audio_buffer)[-self.chunk_size:])
                        
                        # Voice Activity Detection
                        if self._is_speech(chunk_data):
                            self.processing_queue.put({
                                'audio': chunk_data.copy(),
                                'timestamp': datetime.now().isoformat(),
                                'level': audio_level
                            })
                            self.silence_duration = 0
                        else:
                            self.silence_duration += CHUNK / self.sample_rate
                    
                except Exception as e:
                    self.logger.error(f"Error in audio recording: {str(e)}")
                    break
            
        except Exception as e:
            self.logger.error(f"Failed to initialize audio stream: {str(e)}")
        finally:
            if 'stream' in locals():
                stream.stop_stream()
                stream.close()
            audio.terminate()
            self.logger.info("Audio recording stopped")
    
    def _processing_loop(self):
        """Audio processing loop - runs in separate thread"""
        self.is_processing = True
        
        while self.is_processing:
            try:
                # Get audio chunk from queue (with timeout)
                try:
                    chunk_data = self.processing_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                
                # Process the audio chunk
                self._process_audio_chunk(chunk_data)
                
                # Mark task as done
                self.processing_queue.task_done()
                
            except Exception as e:
                self.logger.error(f"Error in processing loop: {str(e)}")
                time.sleep(0.1)
        
        self.logger.info("Audio processing stopped")
    
    def _process_audio_chunk(self, chunk_data: Dict[str, Any]):
        """Process a single audio chunk"""
        try:
            audio = chunk_data['audio']
            timestamp = chunk_data['timestamp']
            
            # Transcribe audio
            transcription = self._transcribe_chunk(audio)
            
            if transcription and transcription.strip():
                # Detect language
                language, confidence = self._detect_language(transcription)
                
                # Detect speaker (simplified)
                speaker = self._detect_speaker_change(audio, transcription)
                
                # Store results
                transcription_entry = {
                    'text': transcription,
                    'timestamp': timestamp,
                    'speaker': speaker,
                    'language': language,
                    'confidence': confidence
                }
                
                self.transcription_history.append(transcription_entry)
                
                # Update language history if changed
                if language != self.current_language:
                    self.language_history.append({
                        'language': language,
                        'confidence': confidence,
                        'timestamp': timestamp
                    })
                    self.current_language = language
                    
                    if self.on_language_detected:
                        self.on_language_detected(language, confidence)
                
                # Update speaker history if changed
                if speaker != self.current_speaker:
                    self.speaker_history.append({
                        'speaker': speaker,
                        'timestamp': timestamp,
                        'previous_speaker': self.current_speaker
                    })
                    self.current_speaker = speaker
                    
                    if self.on_speaker_change:
                        self.on_speaker_change(speaker, timestamp)
                
                # Callback for new transcription
                if self.on_transcription:
                    self.on_transcription(transcription_entry)
                
                self.logger.info(f"Processed: {transcription[:50]}...")
        
        except Exception as e:
            self.logger.error(f"Error processing audio chunk: {str(e)}")
    
    def _transcribe_chunk(self, audio: np.ndarray) -> str:
        """Transcribe audio chunk using Whisper"""
        try:
            if self.models and 'speech_processor' in self.models:
                # Prepare input
                inputs = self.models['speech_processor'](
                    audio,
                    sampling_rate=self.sample_rate,
                    return_tensors="pt"
                )
                
                # Generate transcription
                with torch.no_grad():
                    generated_ids = self.models['speech_model'].generate(
                        inputs["input_features"],
                        max_length=100  # Limit for real-time processing
                    )
                
                transcription = self.models['speech_processor'].batch_decode(
                    generated_ids, skip_special_tokens=True
                )[0]
                
                return transcription.strip()
            
            return ""
        
        except Exception as e:
            self.logger.error(f"Transcription error: {str(e)}")
            return ""
    
    def _detect_language(self, text: str) -> tuple[str, float]:
        """Detect language of transcribed text"""
        try:
            if self.models and 'lang_detector' in self.models and text.strip():
                result = self.models['lang_detector'](text)[0]
                return result['label'], result['score']
            return "en", 1.0
        except Exception as e:
            self.logger.error(f"Language detection error: {str(e)}")
            return "en", 1.0
    
    def _detect_speaker_change(self, audio: np.ndarray, transcription: str) -> str:
        """Simple speaker change detection"""
        # This is a simplified version
        # In production, you'd use more sophisticated speaker embedding models
        try:
            # Extract basic audio features
            mfcc = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=13)
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)
            
            # Simple heuristic for speaker change (demo purposes)
            # In reality, you'd compare speaker embeddings
            if len(self.transcription_history) > 0:
                # Random chance of speaker change for demo
                if np.random.random() < 0.1:  # 10% chance
                    current_num = int(self.current_speaker.split()[1])
                    return f"Speaker {2 if current_num == 1 else 1}"
            
            return self.current_speaker
        
        except Exception as e:
            self.logger.error(f"Speaker detection error: {str(e)}")
            return self.current_speaker
    
    def _is_speech(self, audio: np.ndarray) -> bool:
        """Voice Activity Detection"""
        try:
            # Convert to 16-bit PCM
            pcm = (audio * 32767).astype(np.int16)
            
            # VAD requires specific frame sizes (10, 20, or 30 ms)
            frame_duration = 30  # ms
            frame_size = int(self.sample_rate * frame_duration / 1000)
            
            # Process in frames
            frames = [pcm[i:i+frame_size] for i in range(0, len(pcm) - frame_size, frame_size)]
            
            speech_frames = 0
            for frame in frames:
                if len(frame) == frame_size:
                    is_speech = self.vad.is_speech(frame.tobytes(), self.sample_rate)
                    if is_speech:
                        speech_frames += 1
            
            # Consider it speech if >50% of frames contain speech
            return speech_frames > len(frames) * 0.5
        
        except Exception as e:
            self.logger.error(f"VAD error: {str(e)}")
            return True  # Default to assuming speech
    
    def _compile_full_transcription(self) -> str:
        """Compile full transcription from history"""
        if not self.transcription_history:
            return ""
        
        # Group by speaker for better formatting
        transcription_parts = []
        current_speaker = None
        current_text = []
        
        for entry in self.transcription_history:
            if entry['speaker'] != current_speaker:
                if current_text:
                    transcription_parts.append(f"{current_speaker}: {' '.join(current_text)}")
                current_speaker = entry['speaker']
                current_text = [entry['text']]
            else:
                current_text.append(entry['text'])
        
        # Add final speaker
        if current_text:
            transcription_parts.append(f"{current_speaker}: {' '.join(current_text)}")
        
        return "\n\n".join(transcription_parts)
    
    def _clear_session_data(self):
        """Clear session data for new session"""
        self.transcription_history.clear()
        self.speaker_history.clear()
        self.language_history.clear()
        self.audio_buffer.clear()
        
        # Clear processing queue
        while not self.processing_queue.empty():
            try:
                self.processing_queue.get_nowait()
            except queue.Empty:
                break
    
    def get_current_status(self) -> Dict[str, Any]:
        """Get current processing status"""
        return {
            "is_recording": self.is_recording,
            "is_processing": self.is_processing,
            "session_id": self.current_session_id,
            "current_speaker": self.current_speaker,
            "current_language": self.current_language,
            "transcription_segments": len(self.transcription_history),
            "speakers_detected": len(set(s["speaker"] for s in self.speaker_history)),
            "languages_detected": len(set(l["language"] for l in self.language_history)),
            "silence_duration": self.silence_duration,
            "buffer_size": len(self.audio_buffer),
            "queue_size": self.processing_queue.qsize()
        }
    
    def get_recent_transcription(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent transcription entries"""
        return self.transcription_history[-limit:] if self.transcription_history else []
    
    def export_session_data(self, format: str = 'json') -> str:
        """Export current session data in specified format"""
        data = {
            "session_id": self.current_session_id,
            "transcription_history": self.transcription_history,
            "speaker_history": self.speaker_history,
            "language_history": self.language_history,
            "full_transcription": self._compile_full_transcription(),
            "exported_at": datetime.now().isoformat()
        }
        
        if format.lower() == 'json':
            return json.dumps(data, indent=2)
        else:
            # Simple text format
            return self._compile_full_transcription()


class StreamlitRealTimeIntegration:
    """
    Integration class for using RealTimeAudioProcessor with Streamlit
    Handles session state and provides UI update mechanisms
    """
    
    def __init__(self, models):
        self.models = models
        self.processor = None
    
    def initialize_processor(self):
        """Initialize the real-time processor"""
        if not self.processor:
            self.processor = RealTimeAudioProcessor(self.models)
            
            # Set up callbacks for Streamlit integration
            self.processor.on_transcription = self._on_transcription_callback
            self.processor.on_speaker_change = self._on_speaker_change_callback
            self.processor.on_language_detected = self._on_language_detected_callback
            self.processor.on_audio_level = self._on_audio_level_callback
    
    def _on_transcription_callback(self, transcription_entry):
        """Callback for new transcription - updates Streamlit session state"""
        # This would update Streamlit session state for real-time UI updates
        pass
    
    def _on_speaker_change_callback(self, speaker, timestamp):
        """Callback for speaker change - updates Streamlit session state"""
        pass
    
    def _on_language_detected_callback(self, language, confidence):
        """Callback for language detection - updates Streamlit session state"""
        pass
    
    def _on_audio_level_callback(self, level):
        """Callback for audio level - updates Streamlit session state"""
        pass
