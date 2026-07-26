from torchvision.datasets import Flowers102

dataset = Flowers102(
    root="dataset",
    split="train",
    download=True
)

sample = dataset[0]

print(type(sample))
print("Number of items:", len(sample))
print(sample)

