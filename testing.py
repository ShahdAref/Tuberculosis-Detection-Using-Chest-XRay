from customtkinter import *
from tkinter import filedialog
from PIL import Image
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
from keras.models import load_model
import os


os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
set_appearance_mode("system")
set_default_color_theme("blue")
# Load model
model = load_model('best_tb_model.keras', compile=False, safe_mode=False)

# IMPORTANT: Call the model once to initialize it
dummy_input = tf.random.normal((1, 224, 224, 3))
_ = model(dummy_input)

class TBApp(CTk):
    def __init__(self):
        super().__init__()

        self.title("Chest X-Ray For TB Detection")
        self.geometry("500x400")

        title_font =CTkFont(family="Times New Roman", size=22, weight="bold")
        button_font =CTkFont(family="Times New Roman", size=16)

        self.label =CTkLabel(
            self, 
            text="Add Chest X-Ray Image", 
            font=title_font
        )
        self.label.pack(pady=50) 

   
        self.btn_select =CTkButton(
            self, 
            text=" ADD ", 
            command=self.open_file_dialog,
            fg_color="#586375",      
            text_color="#131821",   
            hover_color="#464e5c",  
            font=button_font
        )
        self.btn_select.pack(pady=20)

    def open_file_dialog(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png")]
        )
        if file_path:
            try:
                run_explainability(model, file_path)
            except Exception as e:
                print(f"Error: {str(e)}") 


def run_explainability(model, img_path):
    # Check if image exists
    if not os.path.exists(img_path):
        print(f"Error: Image not found at {img_path}")
        return
    
    # Prepare image
    img = tf.keras.utils.load_img(img_path, target_size=(224, 224))
    img_array = tf.keras.utils.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Get prediction
    predictions = model.predict(img_array, verbose=0)
    pred_index = np.argmax(predictions[0])
    label = 'TB' if pred_index == 1 else 'Normal'
    confidence = predictions[0][pred_index]
    print(f"Prediction: {label} ({confidence:.2%})")
    
    # Get last conv layer
    last_conv_layer = model.get_layer('last_conv_layer')
    
    # Create a model that outputs conv layer and final predictions
    # IMPORTANT: Use model.outputs (plural) not model.output
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.outputs[0]]  # Fixed here
    )
    
    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[0, pred_index]
    
    grads = tape.gradient(loss, conv_outputs)
    
    if grads is None:
        print("Gradients are None - using fallback method")
        # Fallback: use absolute values of conv outputs as heatmap
        heatmap = tf.reduce_mean(tf.abs(conv_outputs[0]), axis=-1).numpy()
    else:
        # CORRECT Grad-CAM implementation
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        # Weight the conv outputs by the pooled gradients
        heatmap = tf.reduce_sum(tf.multiply(conv_outputs[0], pooled_grads[:, tf.newaxis, tf.newaxis]), axis=-1).numpy()
    
    # Normalize heatmap to [0, 1]
    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (np.max(heatmap) + 1e-8)
    
    # Visualize
    original = cv2.imread(img_path)
    if original is None:
        print(f"Error: Could not read image with OpenCV at {img_path}")
        return
        
    original = cv2.resize(original, (224, 224))
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    superimposed = cv2.addWeighted(original, 0.6, heatmap_colored, 0.4, 0)
    superimposed = cv2.cvtColor(superimposed, cv2.COLOR_BGR2RGB)
    
    # Display results
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title(f"Original: {label}")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(heatmap_resized, cmap='jet')
    plt.title("Grad-CAM Heatmap")
    plt.axis('off')
    plt.colorbar()
    
    plt.subplot(1, 3, 3)
    plt.imshow(superimposed)
    plt.title(f"Overlay: {label} ({confidence:.2%})")
    plt.axis('off')
    
    
    plt.tight_layout()

    os.makedirs("results", exist_ok=True)

    image_name = os.path.splitext(os.path.basename(img_path))[0]

    plt.savefig(
        f"results/{image_name}_prediction.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# Test The model with GUI
if __name__ == "__main__":
    app = TBApp()
    app.mainloop()

# Test the model using path
#test_img = r""
#run_explainability(model, test_img)