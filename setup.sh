#!/bin/bash
# Setup script for KVKK RAG Pipeline

set -e  # Exit on error

echo "================================"
echo "KVKK RAG Pipeline Setup"
echo "================================"
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Found Python $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv
echo "✓ Virtual environment created"

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip
echo "✓ pip upgraded"

# Install requirements
echo ""
echo "Installing dependencies..."
echo "This may take a few minutes..."
pip install -r requirements.txt
echo "✓ Dependencies installed"

# Check Ollama
echo ""
echo "Checking for Ollama..."
if command -v ollama &> /dev/null; then
    echo "✓ Ollama is installed"

    # Check if Ollama is running
    if ollama list &> /dev/null; then
        echo "✓ Ollama is running"
        echo ""
        echo "Available models:"
        ollama list
    else
        echo "⚠ Ollama is installed but not running"
        echo "Please start Ollama and run: ollama pull llama3:8b"
    fi
else
    echo "✗ Ollama is not installed"
    echo ""
    echo "Please install Ollama from: https://ollama.ai"
    echo "Then run: ollama pull llama3:8b"
fi

# Create data directory reminder
echo ""
echo "================================"
echo "Setup Complete!"
echo "================================"
echo ""
echo "Next steps:"
echo "1. Add your KVKK PDF files to the 'data/' directory"
echo "2. (Optional) Review and modify experiments/default_config.yaml"
echo "3. Run the pipeline:"
echo ""
echo "   python main.py"
echo ""
echo "For interactive mode:"
echo "   python main.py --interactive"
echo ""
echo "For help:"
echo "   python main.py --help"
echo ""
echo "To activate the virtual environment in future sessions:"
echo "   source venv/bin/activate"
echo ""
