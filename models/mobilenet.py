from keras.applications import MobileNetV2
from keras.layers import GlobalAveragePooling2D
from keras.models import Model
from keras import Input


def build_mobilenet():

    inputs = Input(shape=(224, 224, 3))

    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_tensor=inputs
    )

    # Freeze backbone
    for layer in base_model.layers:
        layer.trainable = False

    x = GlobalAveragePooling2D()(base_model.output)

    model = Model(
        inputs=inputs,
        outputs=x
    )

    return model


if __name__ == "__main__":

    model = build_mobilenet()

    model.summary()