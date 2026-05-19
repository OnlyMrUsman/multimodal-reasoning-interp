"""Verify the whole ML stack imports correctly."""
import torch
import transformers
import datasets
import accelerate
import peft
import bitsandbytes as bnb
import trl
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib

print(f"torch:        {torch.__version__}")
print(f"transformers: {transformers.__version__}")
print(f"datasets:     {datasets.__version__}")
print(f"accelerate:   {accelerate.__version__}")
print(f"peft:         {peft.__version__}")
print(f"bitsandbytes: {bnb.__version__}")
print(f"trl:          {trl.__version__}")
print(f"pillow:       {Image.__version__}")
print(f"pandas:       {pd.__version__}")
print(f"numpy:        {np.__version__}")
print(f"matplotlib:   {matplotlib.__version__}")
print("Full ML stack imports cleanly.")