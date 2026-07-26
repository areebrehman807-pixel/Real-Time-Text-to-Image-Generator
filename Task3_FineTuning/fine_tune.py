import torch
from diffusers import StableDiffusionPipeline
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load Stable Diffusion model
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

# Use CPU
pipe = pipe.to("cpu")

# Text prompt
prompt = "A futuristic city at sunset"

print("Generating image...")

# Generate image
image = pipe(prompt).images[0]

# Save image
image.save("outputs/generated_image.png")

print("Image saved successfully!")