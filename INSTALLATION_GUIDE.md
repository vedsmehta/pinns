# 🚀 Installation Guide - Microneedle PINN Design Optimization System

This guide will walk you through setting up the complete PINN system for microneedle design optimization.

## 📋 Prerequisites

### **System Requirements**
- **Operating System**: Linux (Ubuntu 18.04+), macOS (10.15+), or Windows 10+
- **Python**: Version 3.9, 3.10, or 3.11 (3.12 not yet fully supported)
- **Memory**: Minimum 8GB RAM, recommended 16GB+
- **Storage**: Minimum 10GB free space
- **GPU**: Optional but recommended for training (NVIDIA with CUDA 11.0+)

### **External Software**
- **OpenFOAM**: For CFD data generation (optional, for full workflow)
- **ParaView**: For CFD visualization (optional)

## 🐍 Python Environment Setup

### **1. Create Virtual Environment**
```bash
# Navigate to project directory
cd /path/to/pinns

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Linux/macOS:
source .venv/bin/activate
# On Windows:
.venv\Scripts\activate
```

### **2. Upgrade Package Manager**
```bash
# Ensure pip is up to date
pip install --upgrade pip
```

## 📦 Install Dependencies

### **Option 1: Install All Dependencies (Recommended)**
```bash
# Install from requirements.txt
pip install -r requirements.txt
```

### **Option 2: Install Core Dependencies Only**
```bash
# Core scientific computing
pip install numpy scipy pandas matplotlib seaborn

# Deep learning framework
pip install torch torchvision lightning

# Web frameworks
pip install flask fastapi uvicorn pydantic

# Data processing
pip install h5py pyvista

# Configuration
pip install hydra-core omegaconf

# Utilities
pip install tqdm plotly jupyter
```

### **Option 3: Install with GPU Support**
```bash
# Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt
```

## 🔧 PINN Framework Installation

### **Install pinnstorch**
```bash
# Install the PINN framework
pip install pinnstorch

# If pinnstorch is not available on PyPI, install from source:
# git clone https://github.com/username/pinnstorch.git
# cd pinnstorch
# pip install -e .
```

## 🧪 Verify Installation

### **1. Test Core Dependencies**
```bash
# Test Python imports
python -c "
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import flask
import fastapi
print('✅ All core dependencies installed successfully!')
"
```

### **2. Test PINN Framework**
```bash
# Test PINN imports
python -c "
import pinnstorch
print('✅ PINN framework installed successfully!')
"
```

### **3. Test GPU Support (if applicable)**
```bash
# Check CUDA availability
python -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU device: {torch.cuda.get_device_name(0)}')
"
```

## 🚀 Quick Start Test

### **1. Test Basic Functionality**
```bash
# Run a simple test
python -c "
from demo_optimization import MicroneedleOptimizer
optimizer = MicroneedleOptimizer()
print('✅ PINN optimizer initialized successfully!')
"
```

### **2. Test Web Interface**
```bash
# Start web interface (in background)
python web_interface.py &
# Open http://localhost:5000 in browser
```

### **3. Test API Server**
```bash
# Start API server (in background)
python api_server.py &
# Test API at http://localhost:8000/docs
```

## 🐳 Docker Installation (Alternative)

### **1. Build Docker Image**
```bash
# Create Dockerfile
cat > Dockerfile << 'EOF'
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 5000 8000

CMD ["python", "api_server.py"]
EOF

# Build image
docker build -t microneedle-pinn .
```

### **2. Run Docker Container**
```bash
# Run container
docker run -p 8000:8000 -p 5000:5000 microneedle-pinn
```

## 🔍 Troubleshooting

### **Common Issues**

#### **1. PyTorch Installation Problems**
```bash
# Clear pip cache
pip cache purge

# Install PyTorch with specific version
pip install torch==1.12.1 torchvision==0.13.1
```

#### **2. CUDA Version Mismatch**
```bash
# Check CUDA version
nvidia-smi

# Install matching PyTorch version
# For CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

#### **3. Memory Issues**
```bash
# Reduce batch size in training scripts
# Modify configs/config.yaml
# Set smaller batch sizes and gradient accumulation
```

#### **4. Import Errors**
```bash
# Check Python path
python -c "import sys; print(sys.path)"

# Reinstall problematic packages
pip uninstall package_name
pip install package_name
```

### **Platform-Specific Issues**

#### **macOS**
```bash
# Install system dependencies
brew install open-mpi
brew install hdf5

# For M1/M2 Macs, use conda instead of pip
conda install pytorch torchvision -c pytorch
```

#### **Windows**
```bash
# Install Visual C++ Build Tools
# Download from Microsoft Visual Studio

# Use conda for better compatibility
conda install pytorch torchvision cpuonly -c pytorch
```

#### **Linux (Ubuntu)**
```bash
# Install system dependencies
sudo apt update
sudo apt install python3-dev build-essential libopenblas-dev

# Install OpenFOAM (optional)
sudo apt install openfoam11
```

## 📚 Next Steps

### **1. Explore the System**
- Read `README.md` for project overview
- Check `DEPLOYMENT_GUIDE.md` for usage instructions
- Review example scripts in the project

### **2. Run Examples**
```bash
# Run optimization demo
python demo_optimization.py

# Run sensitivity analysis
python sensitivity_analysis.py

# Process CFD data
python cfd_data_processor.py
```

### **3. Customize Configuration**
- Modify `configs/config.yaml` for your needs
- Adjust optimization parameters in scripts
- Configure web interface settings

## 🆘 Getting Help

### **Documentation**
- Project README: `README.md`
- Deployment Guide: `DEPLOYMENT_GUIDE.md`
- API Documentation: Available at `http://localhost:8000/docs` when running

### **Support**
- Check GitHub issues for known problems
- Review error logs in `lightning_logs/`
- Test individual components separately

---

**🎉 Congratulations! You now have a fully functional PINN-based microneedle design optimization system.**

**Next step**: Run `python demo_optimization.py` to see the system in action! 