import mlflow
import os


def load_model(model_uri):
    """
    Load model from MLflow
    
    Args:
        model_uri: MLflow model URI (default: latest model)
    
    Returns:
        Loaded MLflow model
    """
    # MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
    MLFLOW_TRACKING_URI = 'http://mlflow_server:5000'
    # 1. Configure MLflow Tracking
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    print('Đây là đường dẫn đến MLFLOW',MLFLOW_TRACKING_URI)
    
    
    # 3. Load model
    model = mlflow.pyfunc.load_model(model_uri)
    
    print("Model loaded successfully!")
    
    return model


if __name__ == "__main__":
    # Test loading model
    MODEL_URI = os.getenv("MODEL_URI")
    model = load_model(MODEL_URI)
    
    # Get feature names
    custom_model_instance = model.unwrap_python_model()
    print("Feature names:", custom_model_instance.feature_names)
