import os
import numpy as np
import keras
from keras import layers
from keras import datasets
from keras import utils
from keras import Sequential
import time
import gc
import tensorflow as tf

from ricci_callback_sample import RicciFlowCallbackPars1

os.environ["CUDA_VISIBLE_DEVICES"]="1"

def train_mnist(config):

    os.environ["CUDA_VISIBLE_DEVICES"]="1"

    N_EPOCHS = config["N_EPOCHS"]
    R_epoch = config["R_EPOCH"]
    R_delta = config["R_DELTA"]
    R_jump = config["R_GAP"]
    SAMPLE_SIZE = config["SAMPLE_SIZE"]

    BEGIN_TRAINING_TIME = time.time()

    # Model / data parameters
    num_classes = 10
    input_shape = (28, 28, 1)

    # Load the data and split it between train and test sets
    (x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

    # Scale images to the [0, 1] range
    x_train = x_train.astype("float32") / 255
    x_test = x_test.astype("float32") / 255
    
    # test_indices = np.random.choice(len(x_test), size=SAMPLE_SIZE, replace=False)

    # x_test = x_test[test_indices]
    # y_test = y_test[test_indices]

    # print(test_indices)

    # Make sure images have shape (28, 28, 1)
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    print("x_train shape:", x_train.shape)
    print(x_train.shape[0], "train samples")
    print(x_test.shape[0], "test samples")

    # convert class vectors to binary class matrices
    y_train = utils.to_categorical(y_train, num_classes)
    y_test = utils.to_categorical(y_test, num_classes)

    total_time_begin = time.time()

    # Build the model
    model = Sequential(
        [
            keras.Input(shape=input_shape),
            layers.Conv2D(32, kernel_size=(3, 3), activation='relu'),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation='relu'),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    # Train the model
    batch_size = 128

    start_time = time.time()

    model.compile(loss="categorical_crossentropy", optimizer='adam', metrics=["accuracy"])

    print("TEST SHAPE", x_test.shape)

    X = x_test

    # print(neighbors)

    ricci_callback = RicciFlowCallbackPars1(X, sample_size = SAMPLE_SIZE, train_or_test="test", R_epoch=R_epoch, R_delta=R_delta, R_jump = R_jump)

    dnn_history = model.fit(x_train, y_train, 
                            batch_size=batch_size, epochs=N_EPOCHS, 
                            validation_split=0.2,
                            callbacks=[ricci_callback])

    # Evaluate the model
    score = model.evaluate(x_test, y_test, verbose=0)
    print("Test loss:", score[0])
    print("Test accuracy:", score[1])

    total_time_end = time.time()

    total_training_time = total_time_end - start_time

    dictionnaire = dict()

    dictionnaire["acc_stop"] = ricci_callback.acc_stop
    dictionnaire["loss_stop"] = ricci_callback.loss_stop
    dictionnaire["val_acc_stop"] = ricci_callback.val_acc_stop
    dictionnaire["val_loss_stop"] = ricci_callback.val_loss_stop
    dictionnaire["epoch_criterion"] = ricci_callback.epoch_criterion
    dictionnaire["time_stop"] = total_training_time
    dictionnaire["time_per_action"] = ricci_callback.time_per_action

    return dictionnaire
