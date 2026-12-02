FROM tensorflow/serving:latest

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-numpy \
    python3-opencv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY faces-model /models/faces-model
COPY web_dist /app/web
COPY cors_proxy.py /app/cors_proxy.py
COPY start_serving.sh /app/start_serving.sh
RUN chmod +x /app/start_serving.sh

ENV MODEL_NAME=faces-model
ENV PORT=8501

EXPOSE 8500
EXPOSE 8501

ENTRYPOINT ["/app/start_serving.sh"]
