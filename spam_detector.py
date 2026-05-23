import numpy as np
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer

messages = [
    "Win money now",
    "Claim your free prize",
    "hello How are you",
    "Let's meet tommorrow",
    "Congratulations you won lottery",
    "call me when you are free"
]

labels = [1,1,0,0,1,0]

#TF-IDF Vectorizer
vectorizer = TfidfVectorizer()

x = vectorizer.fit_transform(messages).toarray()
y = np.array(labels)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(10,activation='relu',input_shape=(x.shape[1],)),
    tf.keras.layers.Dense(1,activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(x,y,epochs=100)

test = ["free lottery win now"]

test_vector = vectorizer.transform(test).toarray()
prediction = model.predict(test_vector)

print("prediction:",prediction)
