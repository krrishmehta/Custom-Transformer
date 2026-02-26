import torch
import torch.nn as nn
import os
from torch.utils.data import DataLoader
from .PreProcessing import EncodeDecode
from .Config import AlphaTest, MiniAlpha
from .GPT_Transformer import AlphaTransformer


class AutoRegressiveAlpha:
    def __init__(self,traintype:str=['test','main']):
        self.__config__ = AlphaTest() if traintype == 'test' else MiniAlpha()
        self.__preprocessing__ = EncodeDecode()
        self.embed_dim = self.__config__.d_model
        self.num_head = self.__config__.num_heads
        self.dff = self.__config__.d_ff
        self.num_layer = self.__config__.layers
        self.vocab_size = self.__config__.vocab_size
        self.max_seq_len = self.__config__.max_seq_len
        self.dropout = self.__config__.dropout
        self.learning_rate = self.__config__.learning_rate

    def __top_p_sampling__(self,logits,p=0.9,temperature=1):
        logits = logits/temperature
        
        probs = torch.softmax(logits,dim=-1)
        
        sorted_probs,sorted_idx = torch.sort(probs,descending=True)
        cummulative_probs = torch.cumsum(sorted_probs,dim=-1)

        cutoff = cummulative_probs>p
        if torch.any(cutoff):
            cutoff_idx = torch.nonzero(cutoff)[0].item()
            cutoff_probs = sorted_probs[:cutoff_idx+1]
            cutoff_index = sorted_idx[:cutoff_idx+1]
            
        cutoff_probs = cutoff_probs/cutoff_probs.sum()
        sampled_probs = torch.multinomial(cutoff_probs,num_samples=1)
        return cutoff_index[sampled_probs].item()
    
    def __count_parameter__(self,model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    def generate(self,modelpath,prompt:str,device,p=0.9,temperature=1,max_length=80):
        # prompt = f"[BOS] {prompt} [SEP]"
        prompt_ids = self.__preprocessing__.encode(prompt)       
        prompt_ids = torch.tensor([prompt_ids]).to(device)
        
        model = AlphaTransformer(self.embed_dim,self.num_head,self.dff,self.num_layer,self.vocab_size,self.max_seq_len,self.dropout).to(device)
        
        model.load_state_dict(torch.load(modelpath,map_location=device))
        print(f"Total model paramters: {self.__count_parameter__(model)}")
        model.eval()
        for _ in range(max_length):
            with torch.no_grad():
                logits = model(prompt_ids)
                logits = logits[:,-1,:]
                
                next_token = self.__top_p_sampling__(logits[0],p=p,temperature=temperature)
                
                next_token = torch.tensor([next_token],device=device)
                next_token = next_token.unsqueeze(1)
                if next_token.item() == 1:
                    break
                prompt_ids = torch.cat((prompt_ids,next_token),1)
            
        return prompt_ids.tolist()
            

def generate_text(prompt:str):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    autoregressive = AutoRegressiveAlpha(traintype='test')
    output = autoregressive.generate('1.5gbmodel.pth',prompt,device,p=0.9,temperature=0.8,max_length=50)
    preprocessing = EncodeDecode()
    text = preprocessing.decode(output[0])
    return text