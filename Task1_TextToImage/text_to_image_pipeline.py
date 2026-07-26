import torch
import torch.nn as nn
import matplotlib.pyplot as plt
class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(100, 256),
            nn.ReLU(),

            nn.Linear(256, 512),
            nn.ReLU(),

            nn.Linear(512, 28 * 28),
            nn.Tanh()
        )

    def forward(self, z):
        return self.model(z)


generator = Generator()

noise = torch.randn(1, 100)

fake_image = generator(noise)

image = fake_image.detach().numpy().reshape(28, 28)

plt.imshow(image, cmap="gray")
plt.title("Generated GAN Image")
plt.show()

plt.imshow(image, cmap="gray")
plt.title("Generated GAN Image")

plt.savefig(
    r"C:\Users\Acer\Desktop\outputs\Task1_TextToImage\generated_gan_image.png"
)

plt.show()