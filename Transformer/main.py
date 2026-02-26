from .Train import Trainer
from .FineTune import FineTuneTrain
from .Generate import AutoRegressiveAlpha,generate_text
import torch
import numpy as np

def main():
    loadcheckpoint = bool(input("Load Checkpoit (True,False): "))
    checkpointpath = input("Enter checkpoint path: ")
    savepath = input("Enter model saving path: ")
    
    tokens = np.load("tokens.npy")
    trainer = Trainer(tokens,traintype='test',loadcheckpoint=loadcheckpoint)
    
def fine_tune():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = FineTuneTrain('test',False)
    trainer.train(device,'')

if __name__ == '__main__':
    print("[1]. Train\n[2]. Generate\n[3]. Fine Tune")
    choice = int(input("Choose any one choice: "))
    if choice==1:
        main()
    elif choice==2:
        while True:
            prompt = input("Enter your prompt: ")
            text = generate_text(prompt)
            print(text)
    elif choice==3:
        fine_tune()