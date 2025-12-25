# AI Models Collection

This repository contains TensorFlow Lite (LiteRT) models optimized for Android NPU benchmarking.

## Models List

### 1. Image Classification
*   **Model:** `mobilenet_v3_small.tflite`
    *   **Type:** MobileNet V3 Small
    *   **Use Case:** Efficient image classification on edge devices.
    *   **Source:** Qualcomm / Hugging Face.
*   **Model:** `mobilenet_v1.tflite`
    *   **Type:** MobileNet V1
    *   **Use Case:** General purpose image classification.
    *   **Source:** TensorFlow Hosted Models.

### 2. Object Detection
*   **Model:** `efficientdet_lite0.tflite`
    *   **Type:** EfficientDet Lite0
    *   **Use Case:** Real-time object detection and bounding box prediction.
    *   **Source:** TensorFlow Hub.

### 3. LLM (Large Language Model)
*   **Model:** `gemma3-270m-it-q8.litertlm`
    *   **Type:** Google Gemma 3 270M (Instruction Tuned, Int8 Quantized)
    *   **Use Case:** On-device generative text, chat, and reasoning.
    *   **Source:** LiteRT Community (Hugging Face).

### 4. Text Embedding
*   **Model:** `all-MiniLM-L6-v2-quant.tflite`
    *   **Type:** MiniLM-L6 v2
    *   **Use Case:** Semantic text similarity, clustering, and retrieval.
    *   **Source:** TensorFlow Hub / SBERT.

### 5. Speech-to-Text (ASR)
*   **Model:** `whisper-tiny-en.tflite`
    *   **Type:** OpenAI Whisper Tiny (English)
    *   **Use Case:** Automatic Speech Recognition and transcription.
    *   **Source:** OpenAI / TFLite Community.

### 6. Audio Processing
*   **Model:** `dtln_quantized.tflite`
    *   **Type:** DTLN (Dual-Signal Transformation LSTM Network)
    *   **Use Case:** Real-time noise suppression and audio cleanup.
    *   **Source:** Brecht Corne / TFLite Community.
