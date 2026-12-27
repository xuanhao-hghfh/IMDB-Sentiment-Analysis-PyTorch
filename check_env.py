import sys
import torch

print(f"python版本：{sys.version}\n"
      f"pytorch版本：{torch.__version__}\n"
      f"cuda是否可用{torch.cuda.is_available()}\n"
)

# CUDA 可用时选择 NVIDIA 显卡，否则在 CPU 上完成检查。
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"选择设备：{device}"
          f"gpu名称：{torch.cuda.get_device_name()}\n"
          )
else:
    device = torch.device("cpu")
    print(f"选择设备：{device}")

# device 只指定目标设备，调用 .to(device) 后再用 a.device 确认张量所在位置。
a = torch.randn(3, 4).to(device)
print(f"内容：{a}\n"
      f"形状：{a.shape}\n"
      f"数据类型：{a.dtype}\n"
      f"所在设备：{a.device}\n")

