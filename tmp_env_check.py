import sys
import platform
import torch
import faiss

print('OS:', platform.platform())
print('Python:', sys.version)
print('PyTorch:', torch.__version__)
print('Faiss:', faiss.__version__)
print('CUDA:', torch.version.cuda)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU-only')
