import os
from glob import glob
import pandas as pd
import numpy as np
import os
import glob
import re
import io
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')
repo_path = 'MobiAct_Dataset_v2.0-MobiFall_Dataset_v2.0'
print("Repository structure:")
for root, dirs, files in os.walk(repo_path):
    level = root.replace(repo_path, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    subindent = ' ' * 2 * (level + 1)
    for file in files[:5]:
        print(f"{subindent}{file}")
    if len(files) > 5:
        print(f"{subindent}... and {len(files) - 5} more files")

def parse_dataset(file_path):
    """Parse MobiAct dataset files with proper metadata handling"""
    metadata = {}
    data_lines = []

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        #parsing metadata
        for line in lines:
            line = line.strip()
            if line.startswith('#'):
                if ':' in line:
                    key_value = line.strip('#').split(':', 1)
                    if len(key_value) == 2:
                        key = key_value[0].strip()
                        value = key_value[1].strip()
                        metadata[key] = value
            elif line and not line.startswith('@') and not line.startswith('DATA'):
                #handling data lines
                if ',' in line:
                    data_lines.append(line)

        #parsing data
        if data_lines:
            # removing extra space and handling format issues
            clean_data = []
            for line in data_lines:
                line = re.sub(r'\s+', ' ', line).replace(' ', ',')
                clean_data.append(line)

            df = pd.read_csv(pd.compat.StringIO('\n'.join(clean_data)),
                            names=['timestamp_ns', 'x', 'y', 'z'])

            for key, value in metadata.items():
                df[key] = value

            #extract additional info from file path
            path_parts = file_path.split(os.sep)
            df['subject'] = path_parts[-4] if len(path_parts) >= 4 else 'unknown'
            df['activity_category'] = path_parts[-3] if len(path_parts) >= 3 else 'unknown'
            df['activity_type'] = path_parts[-2] if len(path_parts) >= 2 else 'unknown'
            df['sensor_type'] = os.path.basename(file_path).split('_')[1]
            df['file_name'] = os.path.basename(file_path)

            return df

    except Exception as e:
        print(f"Error parsing {file_path}: {str(e)}")
        return pd.DataFrame()

    return pd.DataFrame()

def process_dataset_batch(root_folder, max_files=None):
    """Process all files in batches to avoid memory issues"""
    acc_files = glob(os.path.join(root_folder, '**', '*_acc_*.txt'), recursive=True)
    gyo_files = glob(os.path.join(root_folder, '**', '*_gyo_*.txt'), recursive=True)
    all_files = acc_files + gyo_files

    if max_files:
        all_files = all_files[:max_files]
    print(f"Found {len(all_files)} data files")
    all_data = []
    processed_count = 0

    for i, file_path in enumerate(all_files):
        if i % 100 == 0:
            print(f"Processing file {i+1}/{len(all_files)}")

        df = parse_dataset(file_path)
        if not df.empty:
            all_data.append(df)
            processed_count += 1

    print(f"Successfully processed {processed_count} files")

    if all_data:
        return pd.concat(all_data, ignore_index=True)
    return pd.DataFrame()

sample_files = glob.glob('MobiAct_Dataset_v2.0-MobiFall_Dataset_v2.0/**/*_acc_L1.txt', recursive=True)[:3]

for file in sample_files:
    print(f"\nSample file: {file}")
    sample_df = parse_dataset(file)
    if not sample_df.empty:
        print(f"Shape: {sample_df.shape}")
        print(f"Columns: {sample_df.columns.tolist()}")
        print(f"First few rows:\n{sample_df.head(2)}")

def process_in_batches(root_folder, max_files=20):
    """Process dataset in batches to handle memory constraints"""
    acc_files = glob.glob(os.path.join(root_folder, '**', '*_acc_*.txt'), recursive=True)

    if max_files:
        acc_files = acc_files[:max_files]

    print(f"Found {len(acc_files)} accelerometer files")

    all_data = []
    processed_count = 0
    error_count = 0

    #processing files
    for i, file_path in enumerate(acc_files):
        try:
            df = parse_files(file_path)
            if not df.empty:
                all_data.append(df)
                processed_count += 1
                if processed_count % 5 == 0:
                    print(f"Processed {processed_count}/{len(acc_files)} files")
            else:
                error_count += 1
        except Exception as e:
            error_count += 1
            print(f"Failed to process {file_path}: {str(e)}")
            continue

    if all_data:
        final_df = pd.concat(all_data, ignore_index=True)
        print(f"Successfully processed {processed_count} files")
        print(f"Errors encountered: {error_count} files")
        return final_df

    return pd.DataFrame()

def parse_files(file_path):
    """
    Parse individual MobiAct dataset files with comprehensive error handling
    """
    metadata = {}
    data_lines = []
    in_data_section = False

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()

            if line.startswith('@DATA'):
                in_data_section = True
                continue

            if line.startswith('#'):
                if ':' in line:
                    parts = line.strip('#').split(':', 1)
                    if len(parts) == 2:
                        key = parts[0].strip()
                        value = parts[1].strip()
                        metadata[key] = value
                continue

            if in_data_section and line:
                data_lines.append(line)

        #parse the actual sensor data
        if data_lines:
            df = pd.read_csv(
                io.StringIO('\n'.join(data_lines)),
                names=['timestamp_ns', 'accel_x', 'accel_y', 'accel_z'],
                dtype={'timestamp_ns': 'float64', 'accel_x': 'float64',
                       'accel_y': 'float64', 'accel_z': 'float64'}
            )

            # Add metadata as columns
            for key, value in metadata.items():
                df[key] = value

            # extract information from file path
            path_parts = file_path.split(os.sep)
            df['subject_id'] = path_parts[-4] if len(path_parts) >= 4 else 'unknown'
            df['activity_category'] = path_parts[-3] if len(path_parts) >= 3 else 'unknown'
            df['specific_activity'] = path_parts[-2] if len(path_parts) >= 2 else 'unknown'

            # Determine sensor type from filename
            filename = os.path.basename(file_path)
            if '_acc_' in filename:
                df['sensor_type'] = 'accelerometer'
            elif '_gyo_' in filename:
                df['sensor_type'] = 'gyroscope'
            else:
                df['sensor_type'] = 'unknown'

            df['file_name'] = filename

            # Convert timestamp
            df['timestamp_seconds'] = df['timestamp_ns'] / 1e9
            df['relative_time'] = df['timestamp_seconds'] - df['timestamp_seconds'].min()

            return df

    except Exception as e:
        print(f"Error parsing {file_path}: {str(e)}")
        return pd.DataFrame()

    return pd.DataFrame()

def process_dataset_in_batches(root_folder, max_files=20):
    """Process dataset in batches to handle memory constraints"""
    acc_files = glob.glob(os.path.join(root_folder, '**', '*_acc_*.txt'), recursive=True)

    if max_files:
        acc_files = acc_files[:max_files]

    print(f"Found {len(acc_files)} accelerometer files")

    all_data = []
    processed_count = 0
    error_count = 0

    # Process files
    for i, file_path in enumerate(acc_files):
        try:
            df = parse_files(file_path)
            if not df.empty:
                all_data.append(df)
                processed_count += 1
            else:
                error_count += 1
        except Exception as e:
            error_count += 1
            print(f"Failed to process {file_path}: {str(e)}")
            continue

    if all_data:
        final_df = pd.concat(all_data, ignore_index=True)
        print(f"Successfully processed {processed_count} files")
        print(f"Errors encountered: {error_count} files")
        return final_df

    return pd.DataFrame()

repo_path = 'MobiAct_Dataset_v2.0-MobiFall_Dataset_v2.0'
sample_data = process_dataset_in_batches(repo_path, max_files=20)

def clean_and_validate_data(df):
    """Clean the dataset and validate data quality"""
    print("Original data shape:", df.shape)
    if df.empty:
        return df
    df = df.dropna(how='all')
    sensor_cols = ['accel_x', 'accel_y', 'accel_z']
    for col in sensor_cols:
        if col in df.columns:
            df[col] = df[col].fillna(method='ffill').fillna(method='bfill').fillna(df[col].median())
    if len(df) > 0:
        for col in sensor_cols:
            if col in df.columns:
                mean = df[col].mean()
                std = df[col].std()
                df = df[(df[col] >= mean - 3*std) & (df[col] <= mean + 3*std)]

    df = df.drop_duplicates()

    print("Cleaned data shape:", df.shape)
    return df

full_data = process_dataset_in_batches(repo_path, max_files=100)
if not full_data.empty:
    print(f"Full dataset shape: {full_data.shape}")
    # Clean the data
    cleaned_data = clean_and_validate_data(full_data.copy())

    def create_cnn_features(df, window_size=50, step_size=25):
        """
        Create sliding window segments for CNN input
        Each window becomes one sample for the CNN
        """
        features_list = []
        labels_list = []

        # Group by subject and activity
        grouping_cols = ['subject_id', 'specific_activity', 'file_name']
        available_cols = [col for col in grouping_cols if col in df.columns]

        for name, group in df.groupby(available_cols):
            if len(group) < window_size:
                continue

            # Create sliding windows
            for start_idx in range(0, len(group) - window_size + 1, step_size):
                end_idx = start_idx + window_size
                window = group.iloc[start_idx:end_idx]

                # Extract the 3-axis accelerometer data
                accelerometer_data = window[['accel_x', 'accel_y', 'accel_z']].values

                # Create label
                activity = window['specific_activity'].iloc[0].lower()
                is_fall = 1 if any(fall_type in activity for fall_type in ['fol', 'fkl', 'sdl', 'fall']) else 0

                features_list.append(accelerometer_data)
                labels_list.append(is_fall)

        return np.array(features_list), np.array(labels_list)

    print("Creating CNN input features...")
    X_cnn, y_cnn = create_cnn_features(cleaned_data)

    print(f"CNN features shape: {X_cnn.shape}")
    print(f"Labels shape: {y_cnn.shape}")
    print(f"Class distribution: {np.bincount(y_cnn)}")

    #save prepared data
    np.save('X_cnn_features.npy', X_cnn)
    np.save('y_cnn_labels.npy', y_cnn)

try:
    X_cnn = np.load('X_cnn_features.npy')
    y_cnn = np.load('y_cnn_labels.npy')
    print(f"Loaded data: X_shape={X_cnn.shape}, y_shape={y_cnn.shape}")
except:
    print("Please run the feature engineering step first")
    X_cnn, y_cnn = None, None

if X_cnn is not None:
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X_cnn, y_cnn, test_size=0.2, random_state=42, stratify=y_cnn
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    print(f"Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

    # Build CNN model
    def create_cnn_model(input_shape):
        model = Sequential([
            #1
            Conv1D(64, kernel_size=5, activation='relu', input_shape=input_shape),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),

            #2
            Conv1D(128, kernel_size=3, activation='relu'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),

            #3
            Conv1D(256, kernel_size=3, activation='relu'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),

            #fully connected flyers
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(64, activation='relu'),
            Dropout(0.3),

            #op layer
            Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )

        return model

    input_shape = (X_train.shape[1], X_train.shape[2])
    model = create_cnn_model(input_shape)

    model.summary()

    #add callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5)
    ]

    #train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

#evaluate test set
    test_loss, test_accuracy, test_precision, test_recall = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")

    y_pred = (model.predict(X_test) > 0.5).astype(int)
    from sklearn.metrics import classification_report, confusion_matrix

    print(classification_report(y_test, y_pred, target_names=['Non-Fall', 'Fall']))

    print(confusion_matrix(y_test, y_pred))

    plt.figure(figsize=(15, 5))

    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

    model.save('fall_detection_cnn_model.h5')

    def predict_fall(model, accelerometer_data):
        """
        Predict if a sequence of accelerometer data represents a fall
        """
        if len(accelerometer_data.shape) == 2:
            accelerometer_data = np.expand_dims(accelerometer_data, axis=0)

        prediction = model.predict(accelerometer_data)[0][0]
        is_fall = prediction > 0.5
        confidence = prediction if is_fall else 1 - prediction

        return {
            'is_fall': bool(is_fall),
            'confidence': float(confidence),
            'prediction_score': float(prediction)
        }

    sample_data = X_test[0:1]  # Take first sample
    prediction = predict_fall(model, sample_data)
    print(f"Sample prediction: {prediction}")
    print(f"Actual label: {'Fall' if y_test[0] == 1 else 'Non-Fall'}")

def load_and_predict_new_data(model, new_accelerometer_data, window_size=50):
    """
    Load and predict on new accelerometer data
    """
    #ensuring correct shape of data
    if len(new_accelerometer_data) < window_size:
        print(f"Warning: Need at least {window_size} samples, got {len(new_accelerometer_data)}")
        return None

    # sliding windows
    predictions = []
    for i in range(0, len(new_accelerometer_data) - window_size + 1, window_size):
        window = new_accelerometer_data[i:i + window_size]
        prediction = predict_fall(model, window)
        predictions.append(prediction)

    return predictions

def plot_accelerometer_with_predictions(accelerometer_data, predictions):
    """
    Plot accelerometer data with fall predictions
    """
    plt.figure(figsize=(15, 10))

    # Plot accelerometer data
    plt.subplot(3, 1, 1)
    plt.plot(accelerometer_data[:, 0], label='X-axis', alpha=0.7)
    plt.plot(accelerometer_data[:, 1], label='Y-axis', alpha=0.7)
    plt.plot(accelerometer_data[:, 2], label='Z-axis', alpha=0.7)
    plt.title('Accelerometer Data')
    plt.xlabel('Time')
    plt.ylabel('Acceleration')
    plt.legend()

    # Plot magnitude
    plt.subplot(3, 1, 2)
    magnitude = np.sqrt(np.sum(accelerometer_data**2, axis=1))
    plt.plot(magnitude, label='Magnitude', color='purple')
    plt.title('Acceleration Magnitude')
    plt.xlabel('Time')
    plt.ylabel('Magnitude')

    # Plot predictions
    if predictions:
        plt.subplot(3, 1, 3)
        prediction_scores = [p['prediction_score'] for p in predictions]
        plt.plot(prediction_scores, label='Fall Probability', color='red')
        plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Threshold')
        plt.title('Fall Prediction Probability')
        plt.xlabel('Window')
        plt.ylabel('Probability')
        plt.legend()

    plt.tight_layout()
    plt.savefig('accelerometer_with_predictions.png')
    plt.show()

print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")