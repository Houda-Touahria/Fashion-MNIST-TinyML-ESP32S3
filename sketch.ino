
#include <Chirale_TensorFlowLite.h>
#include <Arduino.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "input_data.h"

#define TENSOR_ARENA_SIZE (93 * 1024)

alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];

// Fashion-MNIST labels
const char* class_names[10] = {
  "T-shirt/top",
  "Trouser",
  "Pullover",
  "Dress",
  "Coat",
  "Sandal",
  "Shirt",
  "Sneaker",
  "Bag",
  "Ankle boot"
};

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

void setup() {
  Serial.begin(115200);
  delay(2000);

  Serial.println();
  Serial.println("================================");
  Serial.println(" Fashion-MNIST TinyML Test");
  Serial.println(" ESP32-S3 - CNN INT8");
  Serial.println("================================");

  // Load model
model = tflite::GetModel(
    _content_drive_MyDrive_TinyML_Project_cnn_model_int8_tflite
);

  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERROR: Model schema mismatch!");
    return;
  }

  // Register required operations
  static tflite::MicroMutableOpResolver<8> resolver;

  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddShape();
  resolver.AddStridedSlice();
  resolver.AddPack();
  resolver.AddReshape();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();

  // Create interpreter
  static tflite::MicroInterpreter static_interpreter(
    model,
    resolver,
    tensor_arena,
    //kTensorArenaSize
    TENSOR_ARENA_SIZE
  );

  interpreter = &static_interpreter;

  // Allocate tensors
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: Tensor allocation failed!");
    return;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  if (input == nullptr || output == nullptr) {
    Serial.println("ERROR: Input or output tensor missing!");
    return;
  }

  if (input->type != kTfLiteInt8 ||
      output->type != kTfLiteInt8) {
    Serial.println("ERROR: Expected INT8 tensors!");
    return;
  }

  Serial.println("Model loaded successfully!");

  Serial.print("Model size: ");
Serial.print(_content_drive_MyDrive_TinyML_Project_cnn_model_int8_tflite_len);
  Serial.println(" bytes");

  Serial.print("Tensor Arena used: ");
  Serial.print(interpreter->arena_used_bytes());
  Serial.println(" bytes");

  // Copy test image into input tensor
  for (int i = 0; i < 784; i++) {
    input->data.int8[i] = fashion_input[i];
  }

  // Run inference
  unsigned long start_time = micros();

  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("ERROR: Inference failed!");
    return;
  }

  unsigned long inference_time = micros() - start_time;

  // Find predicted class
  int predicted_class = 0;
  int8_t max_value = -128;

  for (int i = 0; i < 10; i++) {
    int8_t value = output->data.int8[i];

    if (value > max_value) {
      max_value = value;
      predicted_class = i;
    }
  }

  // Display results
  Serial.println("--------------------------------");

  Serial.print("Predicted class: ");
  Serial.println(class_names[predicted_class]);

  Serial.print("Predicted class ID: ");
  Serial.println(predicted_class);

  Serial.print("True class: ");
  Serial.println(class_names[fashion_label]);

  Serial.print("True class ID: ");
  Serial.println(fashion_label);

  Serial.print("Inference time: ");
  Serial.print(inference_time);
  Serial.println(" microseconds");

  Serial.println("--------------------------------");

  if (predicted_class == fashion_label) {
    Serial.println("Prediction: CORRECT");
  } else {
    Serial.println("Prediction: INCORRECT");
  }

  Serial.println("TinyML test completed!");
}

void loop() {
  delay(1000);
}
