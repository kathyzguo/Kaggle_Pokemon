import torch

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(dev)
print(torch.cuda.is_available())
print(torch.version.cuda) 