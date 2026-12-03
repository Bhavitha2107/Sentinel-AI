
import numpy as np


def extract_motion_features(sensor_data):
    """
    Extract 16 statistical features from accelerometer
    and gyroscope readings.

    Expected input shape: (time_steps, 6)
    Columns: ax, ay, az, gx, gy, gz
    """
    data = np.asarray(sensor_data, dtype=np.float32)

    if data.ndim != 2 or data.shape[1] != 6:
        raise ValueError(
            "Expected sensor data with shape (time_steps, 6)."
        )

    if data.shape[0] < 2:
        raise ValueError(
            "At least two sensor readings are required."
        )

    if not np.isfinite(data).all():
        raise ValueError("Sensor data contains invalid values.")

    features = []

    # Mean and standard deviation for six sensor axes
    features.extend(np.mean(data, axis=0))
    features.extend(np.std(data, axis=0))

    # Acceleration magnitude statistics
    acceleration = data[:, :3]
    acc_magnitude = np.linalg.norm(acceleration, axis=1)
    features.append(np.mean(acc_magnitude))
    features.append(np.std(acc_magnitude))

    # Gyroscope magnitude statistics
    gyroscope = data[:, 3:]
    gyro_magnitude = np.linalg.norm(gyroscope, axis=1)
    features.append(np.mean(gyro_magnitude))
    features.append(np.std(gyro_magnitude))

    return np.asarray(features, dtype=np.float32)
