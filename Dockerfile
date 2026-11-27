# vptrack for Raspberry Pi 5 (arm64).
#
#   docker compose build      (on the Pi; takes a few minutes the first time)
#   docker compose up -d
#
# Set DEBIAN_RELEASE to match the Pi's own OS (grep VERSION_CODENAME /etc/os-release)
# so the container's libcamera matches the host kernel's camera drivers.
ARG DEBIAN_RELEASE=bookworm
FROM debian:${DEBIAN_RELEASE}-slim
ARG DEBIAN_RELEASE
ARG OPENCV_VERSION=4.10.0.84

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

# Picamera2 + libcamera come from Raspberry Pi's own apt repository, so they match
# each other. --no-install-recommends keeps the GUI/Qt parts out.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
 && curl -fsSL https://archive.raspberrypi.com/debian/raspberrypi.gpg.key \
      | gpg --dearmor -o /usr/share/keyrings/raspberrypi-archive-keyring.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/raspberrypi-archive-keyring.gpg] http://archive.raspberrypi.com/debian/ ${DEBIAN_RELEASE} main" \
      > /etc/apt/sources.list.d/raspi.list \
 && apt-get update && apt-get install -y --no-install-recommends \
      python3-picamera2 python3-numpy python3-scipy python3-yaml python3-venv python3-pip \
      libgl1 libglib2.0-0 \
 && apt-get purge -y curl gnupg && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

# A venv that can still see the apt-installed Picamera2/numpy/scipy.
RUN python3 -m venv --system-site-packages /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --no-deps opencv-python-headless==${OPENCV_VERSION}
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /app
COPY pyproject.toml README.md ./
COPY vptrack ./vptrack
RUN pip install --no-cache-dir --no-deps .

VOLUME /data
EXPOSE 8080/tcp 55555/udp
ENTRYPOINT ["vptrack"]
CMD ["run", "--config", "/data/config.yaml"]
