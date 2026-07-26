import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# ----------------------------
# Self-Attention Layer
# ----------------------------
class SelfAttention(nn.Module):
    def __init__(self, in_dim):
        super(SelfAttention, self).__init__()

        self.query = nn.Linear(in_dim, in_dim)
        self.key = nn.Linear(in_dim, in_dim)
        self.value = nn.Linear(in_dim, in_dim)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        attention = self.softmax(torch.matmul(Q, K.T))

        output = torch.matmul(attention, V)

        return output
# ----------------------------
# Test Self-Attention
# ----------------------------

x = torch.randn(5, 16)

attention = SelfAttention(16)

result = attention(x)

print("Input Shape :", x.shape)
print("Output Shape:", result.shape)

print(result)
# -----------------------------
# Generator
# -----------------------------
class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(100, 128),
            nn.ReLU(),

            nn.Linear(128, 256),
            nn.ReLU(),

            nn.Linear(256, 16)
        )

        self.attention = SelfAttention(16)

    def forward(self, z):
        x = self.fc(z)
        x = self.attention(x)
        return x
print("\nTesting Generator...")

noise = torch.randn(5,100)

generator = Generator()

fake_data = generator(noise)

print("Noise Shape :", noise.shape)
print("Generated Shape :", fake_data.shape)

print(fake_data)
# -----------------------------
# Discriminator
# -----------------------------
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.attention = SelfAttention(16)

        self.fc = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.attention(x)
        x = self.fc(x)
        return x
print("\nTesting Discriminator...")

discriminator = Discriminator()

decision = discriminator(fake_data)

print("Input Shape :", fake_data.shape)
print("Output Shape :", decision.shape)

print(decision)
# -----------------------------
# Simple GAN Training
# -----------------------------

print("\nStarting Simple GAN Training...")

generator = Generator()
discriminator = Discriminator()

g_optimizer = torch.optim.Adam(generator.parameters(), lr=0.001)
d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.001)

criterion = nn.BCELoss()

for epoch in range(5):

    # Real Data
    real_data = torch.randn(5, 16)
    real_labels = torch.ones(5, 1)

    # Fake Data
    noise = torch.randn(5, 100)
    fake_data = generator(noise)
    fake_labels = torch.zeros(5, 1)

    # ------------------
    # Train Discriminator
    # ------------------
    d_optimizer.zero_grad()

    real_output = discriminator(real_data)
    fake_output = discriminator(fake_data.detach())

    real_loss = criterion(real_output, real_labels)
    fake_loss = criterion(fake_output, fake_labels)

    d_loss = real_loss + fake_loss

    d_loss.backward()
    d_optimizer.step()

    # ------------------
    # Train Generator
    # ------------------
    g_optimizer.zero_grad()

    fake_output = discriminator(fake_data)

    g_loss = criterion(fake_output, real_labels)

    g_loss.backward()
    g_optimizer.step()

    print(f"Epoch {epoch+1} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")