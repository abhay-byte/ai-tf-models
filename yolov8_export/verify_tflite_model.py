import tensorflow as tf
import os
import glob

# Search for the quantized model in the expected directory structure
# The export usually creates a directory like 'yolov8n_saved_model' or 'yolov8n_int8_tflite'
# We'll look for *int8*.tflite or *quant*.tflite
# Search for TFLite models
tflite_files = sorted(glob.glob("**/*.tflite", recursive=True))

if not tflite_files:
    print(f"Error: No TFLite models found.")
    exit(1)

for model_path in tflite_files:
    print(f"\n\n==================================================")
    print(f"Verifying Model: {model_path}")
    print(f"==================================================")

    try:
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        print("=== INPUT DETAILS ===")
        print(f"Shape: {input_details[0]['shape']}")
        print(f"Type: {input_details[0]['dtype']}")
        print(f"Quantization: {input_details[0]['quantization']}")

        print("\n=== OUTPUT DETAILS ===")
        print(f"Shape: {output_details[0]['shape']}")
        print(f"Type: {output_details[0]['dtype']}")
        print(f"Quantization: {output_details[0]['quantization']}")

        if (input_details[0]['dtype'] == tf.int8 or str(input_details[0]['dtype']) == "<class 'numpy.int8'>") and \
           (output_details[0]['dtype'] == tf.int8 or str(output_details[0]['dtype']) == "<class 'numpy.int8'>"):
            print("\n✅ SUCCESS: Full Integer Quantization (INT8 IO) detected!")
        else:
            print("\ninfo: Mixed quantization or Float IO.")
            
    except Exception as e:
        print(f"Error loading model: {e}")
