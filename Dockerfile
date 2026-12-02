FROM tensorflow/serving:latest

COPY faces-model /models/faces-model

ENV MODEL_NAME=faces-model

EXPOSE 8500
EXPOSE 8501
