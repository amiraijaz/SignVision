import tensorflow as tf

def convert_to_tflite(model_path='models/sign_model_v3.h5', quantize=True):
    """Convert TensorFlow model to TFLite format with proper configuration for tensor ops"""
    
    # Load the model
    model = tf.keras.models.load_model(model_path)
    
    # Create TFLite converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Enable TF ops and disable tensor list lowering
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]
    converter._experimental_lower_tensor_list_ops = False
    
    if quantize:
        # Configure optimization settings
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        
        # Optional: Set representative dataset for quantization
        # def representative_dataset():
        #     for _ in range(100):
        #         # Generate sample input data matching your model's input shape
        #         data = np.random.rand(1, 40, 1662)
        #         yield [data.astype(np.float32)]
        # converter.representative_dataset = representative_dataset
    
    try:
        # Convert the model
        print("Converting model to TFLite format...")
        tflite_model = converter.convert()
        
        # Save the model
        output_path = 'models/sign_model.tflite'
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        print(f"Model successfully converted and saved as '{output_path}'")
        print(f"Model size: {len(tflite_model) / 1024 / 1024:.2f} MB")
        
        return True
        
    except Exception as e:
        print(f"Error during conversion: {str(e)}")
        return False

# Run conversion
if __name__ == "__main__":
    success = convert_to_tflite()
    
    if success:
        print("\nNext steps:")
        print("1. Add the TFLite model to your React Native project's assets folder")
        print("2. Update the model path in your React Native code")
        print("3. Make sure to include the TF Lite Support library in your Android/iOS projects")