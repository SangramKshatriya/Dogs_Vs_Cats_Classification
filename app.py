import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress info and warning messages
import tensorflow as tf

import tensorflow as tf
import numpy as np
import gradio as gr
from keras.models import load_model

# Load the trained Keras model
model = load_model("my_dogs_cats_model.h5")

# Define the prediction function
def predict_image(img):
    # Preprocess the image for the model
    # Resize to 256x256 and normalize
    img_resized = tf.image.resize(img, (256, 256))
    img_normalized = img_resized / 255.0
    
    # Add a batch dimension (1, 256, 256, 3)
    img_input = np.expand_dims(img_normalized, axis=0)
    
    # Make a prediction
    prediction = model.predict(img_input)[0][0]
    
    # Convert prediction to human-readable label and confidence
    if prediction > 0.5:
        return "DOG", float(prediction)
    else:
        return "CAT", float(1 - prediction)

# Define the Gradio Interface
interface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="numpy"),
    outputs=[gr.Label(), gr.Label()],
    title="Dog vs. Cat Classifier",
    description="Upload an image of a dog or a cat to see the model's prediction."
)

# Launch the app
interface.launch()