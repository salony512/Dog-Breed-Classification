from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from model import create_model
from data_preprocessing import load_images

X, y = load_images("data/processed/train")

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_cat = to_categorical(y_encoded)

model = create_model((224,224,3), len(set(y)))

model.compile(
    optimizer=Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(X, y_cat, epochs=10, validation_split=0.2)
model.save("models/dog_breed_cnn.h5")
