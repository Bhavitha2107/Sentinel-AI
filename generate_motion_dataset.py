
import numpy as np
from pathlib import Path

from motion_features import extract_motion_features


RANDOM_SEED = 42
SAMPLES_PER_CLASS = 500
TIME_STEPS = 100
OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RANDOM_SEED)


def generate_sensor_window(scenario):
    """Generate a synthetic six-axis sensor window."""
    t = np.linspace(0, 2 * np.pi, TIME_STEPS)
    data = np.zeros((TIME_STEPS, 6), dtype=np.float32)

    # Baseline sensor noise
    data[:, :3] = rng.normal(0, 0.08, (TIME_STEPS, 3))
    data[:, 2] += 1.0  # Approximate gravity on the z-axis
    data[:, 3:] = rng.normal(0, 0.04, (TIME_STEPS, 3))

    if scenario == "normal":
        data[:, 0] += 0.15 * np.sin(t)
        data[:, 1] += 0.10 * np.cos(t)

    elif scenario == "fall":
        # Simulated impact followed by a changed orientation
        impact = rng.integers(35, 65)
        data[impact, :3] += rng.normal(0, 3.0, 3)
        data[impact:, 2] = rng.normal(
            0.2, 0.08, TIME_STEPS - impact
        )
        data[impact:, 3:] += rng.normal(
            0, 1.0, (TIME_STEPS - impact, 3)
        )

    elif scenario == "shaking":
        frequency = rng.uniform(5, 12)
        amplitude = rng.uniform(0.8, 2.0)
        data[:, 0] += amplitude * np.sin(frequency * t)
        data[:, 1] += amplitude * np.cos(frequency * t)
        data[:, 3:] += rng.normal(0, 0.8, (TIME_STEPS, 3))

    return data


def main():
    features = []
    labels = []

    for scenario in ("normal", "fall", "shaking"):
        for _ in range(SAMPLES_PER_CLASS):
            sensor_data = generate_sensor_window(scenario)
            feature_vector = extract_motion_features(sensor_data)

            features.append(feature_vector)
            labels.append(scenario)

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)

    # Shuffle reproducibly
    order = rng.permutation(len(y))
    X = X[order]
    y = y[order]

    output_path = OUTPUT_DIR / "motion_dataset.npz"
    np.savez_compressed(output_path, X=X, y=y)

    print("Motion dataset created successfully.")
    print("Dataset path:", output_path.resolve())
    print("Feature matrix shape:", X.shape)
    print("Labels shape:", y.shape)
    print("Classes:", {
        label: int(np.sum(y == label))
        for label in np.unique(y)
    })
    print("All features finite:", bool(np.isfinite(X).all()))


if __name__ == "__main__":
    main()
