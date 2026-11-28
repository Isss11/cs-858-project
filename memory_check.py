import torch

def main():
    print(torch.cuda.memory_summary(device=None, abbreviated=False))


if __name__ == "__main__":
    main()
