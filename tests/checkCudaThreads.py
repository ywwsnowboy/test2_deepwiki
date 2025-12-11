
import os
import torch

def main():
    # 获取CPU逻辑核心数（线程数）
    cpu_threads = os.cpu_count()
    print(f"CPU Logical Processors (Threads): {cpu_threads}")
    
    # 顺便检查CUDA信息（根据文件名猜测你可能也关心这个）
    if torch.cuda.is_available():
        print(f"CUDA Available: Yes")
        print(f"CUDA Device Count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"Device {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("CUDA Available: No")

if __name__ == "__main__":
    main()
