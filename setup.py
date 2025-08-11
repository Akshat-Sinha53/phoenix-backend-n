#!/usr/bin/env python3
"""
Setup script for Phoenix Audio Intelligence Platform
Handles installation, configuration, and model downloads
"""

import os
import sys
import subprocess
import platform
from pathlib import Path
import json
import time
import urllib.request
from typing import List, Dict, Optional
import argparse

# Add project directory to path
PROJECT_DIR = Path(__file__).parent
sys.path.insert(0, str(PROJECT_DIR))

from config import (
    PROJECT_NAME, PROJECT_VERSION, PROJECT_DESCRIPTION,
    ModelConfig, AudioConfig, LanguageConfig, validate_config
)

class PhoenixSetup:
    """Phoenix Audio Intelligence Platform Setup Manager"""
    
    def __init__(self):
        self.project_dir = PROJECT_DIR
        self.python_executable = sys.executable
        self.is_windows = platform.system() == "Windows"
        self.setup_log = []
    
    def log(self, message: str, level: str = "INFO"):
        """Log setup progress"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] {level}: {message}"
        print(log_entry)
        self.setup_log.append(log_entry)
    
    def run_command(self, command: List[str], description: str = "", check: bool = True) -> bool:
        """Run a system command with error handling"""
        try:
            self.log(f"Running: {' '.join(command)}")
            if description:
                self.log(description)
            
            result = subprocess.run(
                command,
                check=check,
                capture_output=True,
                text=True,
                cwd=self.project_dir
            )
            
            if result.stdout:
                self.log(f"Output: {result.stdout.strip()}")
            
            return True
            
        except subprocess.CalledProcessError as e:
            self.log(f"Command failed: {e}", "ERROR")
            if e.stderr:
                self.log(f"Error output: {e.stderr}", "ERROR")
            return False
        except Exception as e:
            self.log(f"Unexpected error: {e}", "ERROR")
            return False
    
    def check_python_version(self) -> bool:
        """Check if Python version is compatible"""
        self.log("Checking Python version...")
        
        version = sys.version_info
        min_version = (3, 8)
        
        if version[:2] < min_version:
            self.log(f"Python {min_version[0]}.{min_version[1]}+ required. Found {version.major}.{version.minor}", "ERROR")
            return False
        
        self.log(f"Python {version.major}.{version.minor}.{version.micro} - OK")
        return True
    
    def check_system_dependencies(self) -> bool:
        """Check system-level dependencies"""
        self.log("Checking system dependencies...")
        
        dependencies_ok = True
        
        # Check for ffmpeg
        try:
            subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
            self.log("FFmpeg - OK")
        except (subprocess.CalledProcessError, FileNotFoundError):
            self.log("FFmpeg not found. Audio format support may be limited.", "WARNING")
            if self.is_windows:
                self.log("Install FFmpeg from: https://ffmpeg.org/download.html", "WARNING")
            else:
                self.log("Install FFmpeg: sudo apt-get install ffmpeg (Ubuntu/Debian) or brew install ffmpeg (macOS)", "WARNING")
        
        # Check for git
        try:
            subprocess.run(['git', '--version'], capture_output=True, check=True)
            self.log("Git - OK")
        except (subprocess.CalledProcessError, FileNotFoundError):
            self.log("Git not found. Some model downloads may fail.", "WARNING")
        
        return dependencies_ok
    
    def create_virtual_environment(self, force: bool = False) -> bool:
        """Create virtual environment"""
        venv_path = self.project_dir / "venv"
        
        if venv_path.exists() and not force:
            self.log("Virtual environment already exists")
            return True
        
        self.log("Creating virtual environment...")
        
        if force and venv_path.exists():
            import shutil
            shutil.rmtree(venv_path)
            self.log("Removed existing virtual environment")
        
        success = self.run_command([
            self.python_executable, "-m", "venv", str(venv_path)
        ], "Creating virtual environment")
        
        if success:
            self.log(f"Virtual environment created at {venv_path}")
            
            # Update python executable to use venv
            if self.is_windows:
                self.python_executable = str(venv_path / "Scripts" / "python.exe")
            else:
                self.python_executable = str(venv_path / "bin" / "python")
        
        return success
    
    def install_requirements(self) -> bool:
        """Install Python requirements"""
        self.log("Installing Python requirements...")
        
        requirements_file = self.project_dir / "requirements.txt"
        if not requirements_file.exists():
            self.log("requirements.txt not found", "ERROR")
            return False
        
        # Upgrade pip first
        self.run_command([
            self.python_executable, "-m", "pip", "install", "--upgrade", "pip"
        ], "Upgrading pip")
        
        # Install requirements
        success = self.run_command([
            self.python_executable, "-m", "pip", "install", "-r", str(requirements_file)
        ], "Installing requirements")
        
        return success
    
    def install_pytorch(self) -> bool:
        """Install PyTorch with appropriate configuration"""
        self.log("Installing PyTorch...")
        
        # Detect if CUDA is available
        try:
            import torch
            if torch.cuda.is_available():
                self.log(f"CUDA detected: {torch.version.cuda}")
                cuda_version = torch.version.cuda
            else:
                self.log("CUDA not available, installing CPU version")
                cuda_version = None
        except ImportError:
            self.log("PyTorch not installed, detecting CUDA...")
            cuda_version = self._detect_cuda()
        
        # Install appropriate PyTorch version
        if cuda_version:
            # Install CUDA version
            torch_command = [
                self.python_executable, "-m", "pip", "install",
                "torch", "torchaudio", "--index-url",
                "https://download.pytorch.org/whl/cu118"
            ]
        else:
            # Install CPU version
            torch_command = [
                self.python_executable, "-m", "pip", "install",
                "torch", "torchaudio", "--index-url",
                "https://download.pytorch.org/whl/cpu"
            ]
        
        return self.run_command(torch_command, "Installing PyTorch")
    
    def _detect_cuda(self) -> Optional[str]:
        """Detect CUDA version on system"""
        try:
            result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
            if result.returncode == 0:
                # Basic CUDA detection - in production, use more sophisticated method
                return "11.8"  # Default to CUDA 11.8
        except FileNotFoundError:
            pass
        return None
    
    def download_models(self, models_to_download: List[str] = None) -> bool:
        """Download and cache required models"""
        self.log("Downloading models...")
        
        if models_to_download is None:
            models_to_download = [
                ModelConfig.SPEECH_MODEL,
                ModelConfig.TRANSLATION_MODEL,
                ModelConfig.LANGUAGE_DETECTION_MODEL,
                ModelConfig.SUMMARIZATION_MODEL
            ]
        
        try:
            # Test if transformers is available
            subprocess.run([
                self.python_executable, "-c", 
                "from transformers import AutoProcessor; print('Transformers available')"
            ], check=True, capture_output=True)
            
            # Download each model
            for model_name in models_to_download:
                self.log(f"Downloading model: {model_name}")
                
                # Use Python script to download model
                download_script = f"""
from transformers import AutoProcessor, AutoModel, AutoTokenizer, AutoModelForSpeechSeq2Seq, AutoModelForSeq2SeqLM
import sys

model_name = "{model_name}"
try:
    if "whisper" in model_name.lower():
        processor = AutoProcessor.from_pretrained(model_name)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name)
    elif "translation" in model_name.lower() or "opus-mt" in model_name.lower() or "m2m100" in model_name.lower():
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    elif "bart" in model_name.lower():
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    else:
        # Generic approach
        try:
            processor = AutoProcessor.from_pretrained(model_name)
        except:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            model = AutoModel.from_pretrained(model_name)
        except:
            pass
    
    print(f"Successfully downloaded {{model_name}}")
except Exception as e:
    print(f"Failed to download {{model_name}}: {{e}}")
    sys.exit(1)
                """
                
                success = self.run_command([
                    self.python_executable, "-c", download_script
                ], f"Downloading {model_name}", check=False)
                
                if not success:
                    self.log(f"Failed to download {model_name}", "WARNING")
        
        except subprocess.CalledProcessError:
            self.log("Transformers not available, skipping model download", "WARNING")
            return False
        
        self.log("Model download completed")
        return True
    
    def setup_directories(self) -> bool:
        """Create required directories"""
        self.log("Setting up directories...")
        
        directories = [
            self.project_dir / "data",
            self.project_dir / "models", 
            self.project_dir / "temp",
            self.project_dir / "logs",
            self.project_dir / "uploads",
            self.project_dir / "exports"
        ]
        
        for directory in directories:
            directory.mkdir(exist_ok=True, parents=True)
            self.log(f"Created directory: {directory}")
        
        return True
    
    def create_environment_file(self) -> bool:
        """Create .env file with default settings"""
        env_file = self.project_dir / ".env"
        
        if env_file.exists():
            self.log(".env file already exists")
            return True
        
        self.log("Creating .env file...")
        
        env_content = f"""# Phoenix Audio Intelligence Platform Environment Configuration
# Generated by setup.py

# Environment
PHOENIX_ENV=development
PHOENIX_DEBUG=true
PHOENIX_LOG_LEVEL=INFO

# Hugging Face (optional - for private models)
# HUGGINGFACE_TOKEN=your_token_here

# OpenAI (optional - for advanced features)
# OPENAI_API_KEY=your_api_key_here

# Google Cloud (optional - for translation services)
# GOOGLE_CLOUD_PROJECT=your_project_id
# GOOGLE_APPLICATION_CREDENTIALS=path/to/credentials.json

# Azure Speech Services (optional)
# AZURE_SPEECH_KEY=your_key_here
# AZURE_SPEECH_REGION=your_region

# Model cache directory
HF_HOME={self.project_dir / 'models'}

# Application settings
STREAMLIT_SERVER_HEADLESS=true
STREAMLIT_SERVER_PORT=8501
STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
"""
        
        try:
            with open(env_file, 'w') as f:
                f.write(env_content)
            self.log(f"Created .env file at {env_file}")
            return True
        except Exception as e:
            self.log(f"Failed to create .env file: {e}", "ERROR")
            return False
    
    def validate_installation(self) -> bool:
        """Validate the installation"""
        self.log("Validating installation...")
        
        try:
            # Test configuration
            from config import validate_config
            validate_config()
            self.log("Configuration validation - OK")
            
            # Test basic imports
            test_imports = [
                "streamlit",
                "torch", 
                "transformers",
                "librosa",
                "plotly",
                "pandas",
                "numpy"
            ]
            
            for module in test_imports:
                try:
                    subprocess.run([
                        self.python_executable, "-c", f"import {module}; print('{module} - OK')"
                    ], check=True, capture_output=True)
                    self.log(f"Import {module} - OK")
                except subprocess.CalledProcessError:
                    self.log(f"Import {module} - FAILED", "ERROR")
                    return False
            
            # Test main application
            test_script = """
import sys
sys.path.insert(0, '.')
try:
    from app import load_models
    print("Main application - OK")
except Exception as e:
    print(f"Main application - FAILED: {e}")
    sys.exit(1)
            """
            
            success = self.run_command([
                self.python_executable, "-c", test_script
            ], "Testing main application", check=False)
            
            if success:
                self.log("Installation validation - PASSED")
            else:
                self.log("Installation validation - FAILED", "ERROR")
            
            return success
            
        except Exception as e:
            self.log(f"Validation failed: {e}", "ERROR")
            return False
    
    def create_launcher_scripts(self) -> bool:
        """Create launcher scripts for easy startup"""
        self.log("Creating launcher scripts...")
        
        # Python path
        python_path = self.python_executable
        
        # Streamlit launcher script
        if self.is_windows:
            launcher_content = f'''@echo off
echo Starting Phoenix Audio Intelligence Platform...
cd /d "{self.project_dir}"
"{python_path}" -m streamlit run app.py --server.headless=true
pause
'''
            launcher_file = self.project_dir / "start_phoenix.bat"
        else:
            launcher_content = f'''#!/bin/bash
echo "Starting Phoenix Audio Intelligence Platform..."
cd "{self.project_dir}"
"{python_path}" -m streamlit run app.py --server.headless=true
'''
            launcher_file = self.project_dir / "start_phoenix.sh"
        
        try:
            with open(launcher_file, 'w') as f:
                f.write(launcher_content)
            
            if not self.is_windows:
                os.chmod(launcher_file, 0o755)
            
            self.log(f"Created launcher: {launcher_file}")
            
            # Configuration test script
            if self.is_windows:
                test_content = f'''@echo off
echo Testing Phoenix Configuration...
cd /d "{self.project_dir}"
"{python_path}" config.py
pause
'''
                test_file = self.project_dir / "test_config.bat"
            else:
                test_content = f'''#!/bin/bash
echo "Testing Phoenix Configuration..."
cd "{self.project_dir}"
"{python_path}" config.py
'''
                test_file = self.project_dir / "test_config.sh"
            
            with open(test_file, 'w') as f:
                f.write(test_content)
            
            if not self.is_windows:
                os.chmod(test_file, 0o755)
            
            self.log(f"Created test script: {test_file}")
            return True
            
        except Exception as e:
            self.log(f"Failed to create launcher scripts: {e}", "ERROR")
            return False
    
    def save_setup_log(self) -> bool:
        """Save setup log to file"""
        log_file = self.project_dir / "setup.log"
        
        try:
            with open(log_file, 'w') as f:
                f.write('\n'.join(self.setup_log))
            self.log(f"Setup log saved to {log_file}")
            return True
        except Exception as e:
            self.log(f"Failed to save setup log: {e}", "ERROR")
            return False
    
    def full_setup(self, create_venv: bool = True, download_models: bool = True) -> bool:
        """Run full setup process"""
        self.log(f"Starting {PROJECT_NAME} v{PROJECT_VERSION} setup")
        self.log(f"Platform: {platform.system()} {platform.release()}")
        
        setup_steps = [
            ("Check Python version", self.check_python_version),
            ("Check system dependencies", self.check_system_dependencies),
            ("Setup directories", self.setup_directories),
        ]
        
        if create_venv:
            setup_steps.append(("Create virtual environment", self.create_virtual_environment))
        
        setup_steps.extend([
            ("Install PyTorch", self.install_pytorch),
            ("Install requirements", self.install_requirements),
        ])
        
        if download_models:
            setup_steps.append(("Download models", self.download_models))
        
        setup_steps.extend([
            ("Create environment file", self.create_environment_file),
            ("Create launcher scripts", self.create_launcher_scripts),
            ("Validate installation", self.validate_installation),
            ("Save setup log", self.save_setup_log),
        ])
        
        # Execute setup steps
        for step_name, step_function in setup_steps:
            self.log(f"\n{'='*50}")
            self.log(f"Step: {step_name}")
            self.log(f"{'='*50}")
            
            try:
                success = step_function()
                if not success:
                    self.log(f"Setup failed at step: {step_name}", "ERROR")
                    return False
            except Exception as e:
                self.log(f"Setup failed at step {step_name}: {e}", "ERROR")
                return False
        
        self.log(f"\n{'='*50}")
        self.log("🎉 SETUP COMPLETED SUCCESSFULLY! 🎉")
        self.log(f"{'='*50}")
        self.log(f"To start Phoenix:")
        if self.is_windows:
            self.log(f"  Double-click: start_phoenix.bat")
        else:
            self.log(f"  Run: ./start_phoenix.sh")
        self.log(f"  Or: streamlit run app.py")
        self.log(f"")
        self.log(f"Access the application at: http://localhost:8501")
        self.log(f"Setup log saved to: setup.log")
        
        return True

def main():
    """Main setup entry point"""
    parser = argparse.ArgumentParser(description=f"{PROJECT_NAME} Setup")
    parser.add_argument("--no-venv", action="store_true", help="Skip virtual environment creation")
    parser.add_argument("--no-models", action="store_true", help="Skip model downloads")
    parser.add_argument("--force-venv", action="store_true", help="Force recreate virtual environment")
    parser.add_argument("--quick", action="store_true", help="Quick setup (no models, no venv)")
    
    args = parser.parse_args()
    
    setup = PhoenixSetup()
    
    if args.quick:
        create_venv = False
        download_models = False
    else:
        create_venv = not args.no_venv
        download_models = not args.no_models
    
    if args.force_venv:
        setup.create_virtual_environment(force=True)
    
    success = setup.full_setup(
        create_venv=create_venv,
        download_models=download_models
    )
    
    if not success:
        print("\n❌ Setup failed. Check the setup.log file for details.")
        sys.exit(1)

if __name__ == "__main__":
    main()
