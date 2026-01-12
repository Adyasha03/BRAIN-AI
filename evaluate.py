import tensorflow as tf
from tensorflow.keras.datasets import mnist

model = tf.keras.models.load_model("model/brain_ai_mnist_model")

(_, _), (x_test, y_test) = mnist.load_data()
x_test = x_test / 255.0

loss, accuracy = model.evaluate(x_test, y_test)
print("Evaluation accuracy:", accuracy)
