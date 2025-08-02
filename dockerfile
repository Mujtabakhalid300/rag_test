# Use lightweight Python 3.12 image
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Copy all Python files into the container
COPY . .

# Install Python dependencies if requirements.txt exists
RUN if [ -f requirements.txt ]; then pip install --no-cache-dir -r requirements.txt; fi

# Set environment variable to access Ollama on host
ENV OLLAMA_HOST=http://host.docker.internal:11434

# Default command to run your main script
CMD ["python", "rag_ollama.py"]
