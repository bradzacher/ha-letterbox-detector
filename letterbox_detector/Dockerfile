ARG BUILD_FROM
FROM ${BUILD_FROM}

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-numpy \
        python3-opencv \
        python3-pip \
        python3-requests \
        python3-websockets \
        ffmpeg \
    && (pip3 install --no-cache-dir --break-system-packages 'onnxruntime==1.20.1' \
        || pip3 install --no-cache-dir 'onnxruntime==1.20.1') \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /usr/src/letterbox
COPY letterbox.py main.py watch_prune.py lid_roi.py lid_classifier.py decide.py candidates.py ./
COPY models ./models
RUN mkdir -p /etc/services.d/letterbox
COPY run-s6.sh /etc/services.d/letterbox/run
RUN chmod +x /etc/services.d/letterbox/run
