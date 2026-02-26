import torch
import torch.nn as nn
import os
from torch.utils.data import DataLoader
from torch.amp import GradScaler,autocast
from .PreProcessing import EncodeDecode,TextDataset, FineTuneDataProcessing
from .Config import AlphaTest,MiniAlpha
from torch.optim import AdamW
from tqdm import tqdm
from .GPT_Transformer import AlphaTransformer

class Trainer:
    def __init__(self,tokens:list,traintype:str=['test','main'],loadcheckpoint:bool=False):
        self.__config__ = AlphaTest() if traintype == 'test' else MiniAlpha()
        chunks = EncodeDecode().create_seq_len(tokens,self.__config__.max_seq_len)
        self.__dataset__ = TextDataset(chunks)
        self.embed_dim = self.__config__.d_model
        self.dff = self.__config__.d_ff
        self.query_num_head = self.__config__.query_num_head
        self.kv_num_head = self.__config__.kv_num_head
        self.num_layer = self.__config__.layers
        self.vocab_size = self.__config__.vocab_size
        self.max_seq_len = self.__config__.max_seq_len
        self.dropout = self.__config__.dropout
        self.learning_rate = self.__config__.learning_rate
        self.epochs = self.__config__.epochs
        self.batch_size = self.__config__.batch_size
        self.eps = self.__config__.eps
        self.loadcheckpoint = loadcheckpoint
        
    def save_checkpoint(self,model,optimizer,epoch,path):
        checkpoint = {
            'model':model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch
        }
        torch.save(checkpoint,os.path.join(path,'checkpoint.pth'))
    
    def load_checkpoint(self,model,optimizer,path,device):
        if os.path.exists(path):
            checkpoint = torch.load(r'/kaggle/input/tcheckpoint/checkpoint.pth',map_location=device)
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            epoch = checkpoint.get('epoch')
            return epoch
        else:
            return 0
    
    def trainer(self,device,path,savepath):
        dataloader = DataLoader(self.__dataset__,self.__config__.batch_size,shuffle=True)
        model = AlphaTransformer(self.embed_dim,self.dff,self.num_layer,self.vocab_size,self.max_seq_len,self.eps,self.query_num_head,self.kv_num_head,self.dropout,lora_training=False,flash_attn=True).to(device)
        
        optimizer = AdamW(model.parameters(),self.learning_rate)
        crossentropy = nn.CrossEntropyLoss()
        
        scaler = GradScaler()
        
        if self.loadcheckpoint:
            start_epoch = self.load_checkpoint(model,optimizer,path,device)
        else:
            start_epoch = 0
            
        model.train()
        for epoch in tqdm(range(start_epoch,self.epochs)):
            for input_ids,target_ids in dataloader:
                input_ids,target_ids = input_ids.to(device),target_ids.to(device)
                optimizer.zero_grad()
                with autocast(device_type='cuda'):
                    output = model(input_ids)
                    loss = crossentropy(output.view(-1,self.vocab_size),target_ids.view(-1))
                    
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
            print(f"epoch: {epoch+1}/{self.epochs} loss: {loss.item(): .4f}")
            self.save_checkpoint(model,optimizer,epoch+1,path)
        torch.save(model.state_dict(),os.path.join(savepath,'alpha.pth'))      