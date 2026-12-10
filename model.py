"""
RanSMAP 1D-CNN + Stacked LSTM Deep Learning Architecture
Based on Section 5 & Figure 5 of Hirano & Kobayashi (2025).
"""
from research.tf_compat import prepare_tensorflow

# Must run before importing Keras/TensorFlow on Windows.
prepare_tensorflow()

import keras
from keras import layers as L


def build_ransmap_model(
    n_steps: int = 300,
    n_features: int = 23,
    n_classes: int = 2,
    kernel_size: int = 10,
    pool_size: int = 2,
    lstm_units: int = 256
) -> keras.Model:
    """
    Constructs the paper's CNN-LSTM architecture:
    1. Independent 1D-CNN + MaxPooling per feature
    2. Feature concatenation across temporal dimension
    3. Stacked LSTM layers (256 units each)
    4. Softmax classification Dense layer
    """
    inp = L.Input(shape=(n_steps, n_features), name="trace_input")

    branches = []
    for i in range(n_features):
        # Slice single feature channel
        s = L.Lambda(lambda x, idx=i: x[:, :, idx:idx + 1], name=f"slice_feat_{i}")(inp)
        # Conv1D with 1 filter, linear activation, kernel size 10
        c = L.Conv1D(filters=1, kernel_size=kernel_size, activation="linear", name=f"conv1d_feat_{i}")(s)
        # Max pooling with pool size 2
        p = L.MaxPooling1D(pool_size=pool_size, name=f"maxpool_feat_{i}")(c)
        branches.append(p)

    # Concatenate all parallel branches
    if n_features > 1:
        x = L.Concatenate(axis=-1, name="concat_features")(branches)
    else:
        x = branches[0]

    # Two stacked LSTM layers (256 units each)
    x = L.LSTM(lstm_units, return_sequences=True, name="lstm_layer_1")(x)
    x = L.LSTM(lstm_units, return_sequences=False, name="lstm_layer_2")(x)

    # Output classification layer
    out = L.Dense(n_classes, activation="softmax", name="classification_output")(x)

    model = keras.Model(inputs=inp, outputs=out, name="RanSMAP_CNN_LSTM")
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model
