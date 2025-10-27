
#pip install diffusers transformers torch pillow accelerate
from diffusers import StableDiffusionPipeline
import torch
from PIL import Image
import matplotlib.pyplot as plt

# Load the Stable Diffusion model
model_id = "stabilityai/stable-diffusion-2-1"
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
pipe = pipe.to("cuda")

# Generate an image
prompt = "A cat wearingin a jungle"
image = pipe(prompt).images[0]

# Save the image
image.save("cat_t.png")
image.show()

plt.imshow(image)
plt.show()