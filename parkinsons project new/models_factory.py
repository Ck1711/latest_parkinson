import tensorflow as tf
from tensorflow import keras
from keras.applications import EfficientNetB0, EfficientNetB2, EfficientNetB3, EfficientNetB4
from keras.applications import DenseNet121, ResNet50

# ConvNeXtTiny is available from tf.keras.applications in recent TF versions
try:
    from tensorflow.keras.applications import ConvNeXtTiny
except ImportError:
    ConvNeXtTiny = None

_BACKBONE_MAP = {
    "efficientnetb0": EfficientNetB0,
    "efficientnetb2": EfficientNetB2,
    "efficientnetb3": EfficientNetB3,
    "densenet121": DenseNet121,
    "resnet50": ResNet50,
    "convnexttiny": ConvNeXtTiny,
}


def get_backbone(name: str, input_shape=(224, 224, 3), pretrained: bool = True):
    """Return a Keras backbone (no top) for the given name.

    Parameters
    ----------
    name: str
        Identifier of the architecture (e.g., "efficientnetb3").
    input_shape: tuple
        Desired input resolution.
    pretrained: bool
        Load ImageNet weights when True.
    """
    name = name.lower()
    if name not in _BACKBONE_MAP or _BACKBONE_MAP[name] is None:
        raise ValueError(f"Backbone '{name}' is not available in this TensorFlow installation.")
    cls = _BACKBONE_MAP[name]
    weights = "imagenet" if pretrained else None
    return cls(include_top=False, input_shape=input_shape, weights=weights)


def build_classifier(backbone: tf.keras.Model, dropout_rate: float = 0.3) -> tf.keras.Model:
    """Attach GAP, dropout and sigmoid head to a backbone.
    Returns a compiled Keras model ready for training.
    """
    x = backbone.output
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout")(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)
    model = tf.keras.models.Model(inputs=backbone.input, outputs=output, name=backbone.name + "_classifier")
    return model


def get_model(name: str, input_shape=(224, 224, 3), dropout_rate: float = 0.3, pretrained: bool = True):
    """Convenient one‑line factory returning a full classifier model.
    """
    backbone = get_backbone(name, input_shape=input_shape, pretrained=pretrained)
    return build_classifier(backbone, dropout_rate=dropout_rate)
