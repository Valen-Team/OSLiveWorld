FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    DISPLAY=:99 \
    OSLIVEWORLD_HOME=/home/user \
    OSLIVEWORLD_PORT=8765 \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    xvfb \
    x11-utils \
    openbox \
    xdotool \
    scrot \
    fonts-dejavu-core \
    python3 \
    python3-tk \
    python3-pil \
    python3-yaml \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -s /bin/bash user && mkdir -p /app /home/user/workspace /home/user/state /home/user/Desktop

WORKDIR /app
COPY osliveworld /app/osliveworld
COPY docker /app/docker
RUN chmod +x /app/docker/entrypoint.sh && chown -R user:user /home/user

EXPOSE 8765
ENTRYPOINT ["/app/docker/entrypoint.sh"]
