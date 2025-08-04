# Use lightweight Python 3.12 image
FROM python:3.12-slim

# Install essential system packages
RUN apt-get update && apt-get install -y \
    iproute2 \
    curl \
    iputils-ping \
    bash \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN if [ -f requirements.txt ]; then pip install --no-cache-dir -r requirements.txt; fi

# Default command to run bash shell instead of your script
CMD ["bash"]
