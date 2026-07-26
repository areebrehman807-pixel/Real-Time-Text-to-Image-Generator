import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import os

output_dir = r"C:\Users\Acer\Desktop\Project Learn to Build Real Time Text To Image Generator - Gen AI\outputs"

os.makedirs(output_dir, exist_ok=True)

plt.savefig(os.path.join(output_dir, "generated_square.png"))

plt.savefig(os.path.join(output_dir, "generated_circle.png"))
