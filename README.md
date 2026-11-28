# Fashion-MNIST TinyML on XIAO ESP32-S3

## Project Overview
This project demonstrates the deployment of an INT8 quantized Convolutional Neural Network (CNN) on the XIAO ESP32-S3 microcontroller using TensorFlow Lite for Microcontrollers.

The model performs image classification on the Fashion-MNIST dataset, which contains 10 clothing categories.

## Model Information
- **Dataset:** Fashion-MNIST
- **Model:** CNN
- **Framework:** TensorFlow / TensorFlow Lite
- **Quantization:** INT8
- **Model size:** 64,984 bytes
- **Input image:** 28 × 28 grayscale
- **Number of classes:** 10

## Hardware and Simulation
- Seeed XIAO ESP32-S3
- Wokwi Simulator
- TensorFlow Lite for Microcontrollers

## Project Files
- `sketch.ino` – Main Arduino program
- `model_data.h` – Quantized CNN model
- `input_data.h` – Test image and true label
- `diagram.json` – Circuit configuration
- `libraries.txt` – Required library

## Results
The model was successfully loaded and executed on the simulated ESP32-S3.

- **Predicted class:** Ankle boot
- **Predicted class ID:** 9
- **True class:** Ankle boot
- **True class ID:** 9
- **Inference time:** 847,789 microseconds
- **Tensor Arena used:** 15,548 bytes

**Prediction result: CORRECT**

## Conclusion
This project demonstrates the feasibility of deploying an INT8 quantized CNN for image classification on a resource-constrained microcontroller using TensorFlow Lite for Microcontrollers.
