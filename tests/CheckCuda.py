"""
# @Author: m0_66238629@noreply.gitcode.com
# @Date: 2025-12-03 10:42:46
# @LastEditors: m0_66238629@noreply.gitcode.com
# @LastEditTime: 2025-12-03 10:42:46
# @FilePath: /AirCombat/tests/CheckCuda.py
# @Description: 
# @Input: 
# @Output: 
# @
# @Copyright (c) 2025 by ywwsnowboy@outlook.com, All Rights Reserved. 
"""
import torch
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA是否可用: {torch.cuda.is_available()}")
print(f"GPU数量: {torch.cuda.device_count()}")
print(f"当前设备: {torch.cuda.current_device()}")
print(f"设备名称: {torch.cuda.get_device_name(0)}")

# 查看所有设备
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")