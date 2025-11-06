# model_builder.py
# Rebuilds the Hybrid VGG14 + DenseNet121 architecture used in training.

from tensorflow.keras import layers, regularizers, Model
from tensorflow.keras.applications import DenseNet121

def vgg14_style_backbone(input_tensor):
    x = input_tensor
    # Block 1
    x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
    x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    # Block 2
    x = layers.Conv2D(128, (3,3), padding='same', activation='relu')(x)
    x = layers.Conv2D(128, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    # Block 3
    x = layers.Conv2D(256, (3,3), padding='same', activation='relu')(x)
    x = layers.Conv2D(256, (3,3), padding='same', activation='relu')(x)
    x = layers.Conv2D(256, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    # Block 4
    x = layers.Conv2D(512, (3,3), padding='same', activation='relu')(x)
    x = layers.Conv2D(512, (3,3), padding='same', activation='relu')(x)
    x = layers.Conv2D(512, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    return x

def build_hybrid_vgg14_densenet121(input_shape, num_classes,
                                   l2_strength=0.01, dropout_rate=0.45,
                                   densenet_weights='imagenet'):
    """
    Build the hybrid model. Keep API same as training code.
    - input_shape: (H, W, C)
    - num_classes: number of emotion classes
    - densenet_weights: 'imagenet' or None
    """
    img_in = layers.Input(shape=input_shape, name='input_image')

    # VGG-like branch
    vgg_feat = vgg14_style_backbone(img_in)
    vgg_pool = layers.GlobalAveragePooling2D(name='vgg_gap')(vgg_feat)

    # DenseNet121 branch
    try:
        densenet = DenseNet121(include_top=False, weights=densenet_weights, input_shape=input_shape)
    except Exception:
        # in case imagenet weights cannot be fetched, fall back to weights=None
        densenet = DenseNet121(include_top=False, weights=None, input_shape=input_shape)

    densenet.trainable = True
    densenet_feat = densenet(img_in)
    densenet_pool = layers.GlobalAveragePooling2D(name='densenet_gap')(densenet_feat)

    # Merge & classifier
    merged = layers.Concatenate(name='merge_backbones')([vgg_pool, densenet_pool])
    merged = layers.BatchNormalization()(merged)
    merged = layers.Dense(512, activation='relu',
                          kernel_regularizer=regularizers.l2(l2_strength),
                          activity_regularizer=regularizers.l1(1e-4))(merged)
    merged = layers.Dropout(dropout_rate, seed=42)(merged)
    merged = layers.BatchNormalization()(merged)
    merged = layers.Dense(256, activation='relu',
                          kernel_regularizer=regularizers.l2(l2_strength/2))(merged)
    merged = layers.Dropout(dropout_rate * 0.6, seed=24)(merged)
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(merged)
    model = Model(inputs=img_in, outputs=outputs, name='Hybrid_VGG14_DenseNet121')
    return model