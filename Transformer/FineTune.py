import torch
import torch.nn as nn
import os
from torch.utils.data import DataLoader
from torch.amp import GradScaler,autocast
from .PreProcessing import EncodeDecode, FineTuneDataProcessing
from .Config import AlphaTest, MiniAlpha
from torch.optim import AdamW
from tqdm import tqdm
from .GPT_Transformer import AlphaTransformer


def collate(batch):
        inputs,targets = zip(*batch)
        max_len = max(len(x) for x in inputs)
        
        pad_id = EncodeDecode().token_to_id('[PAD]')
        input_padded = [torch.cat([x,torch.full((max_len-len(x),),pad_id)]) for x in inputs]
        targets_padded = [torch.cat([y,torch.full((max_len-len(y),),-100)]) for y in targets]
        attention_mask = [torch.cat([torch.ones(len(x)),torch.zeros(max_len-len(x))]) for x in inputs]
        
        return torch.stack(input_padded),torch.stack(targets_padded),torch.stack(attention_mask)
    
    
class FineTuneTrain:
    def __init__(self,traintype:str=['test','main'],loadcheckpoint:bool=False,lora_train:bool=True):
        self.__config__ = AlphaTest() if traintype == 'test' else MiniAlpha()
        self.embed_dim = self.__config__.d_model
        self.eps = self.__config__.eps
        self.query_num_head = self.__config__.query_num_head
        self.kv_num_head = self.__config__.kv_num_head
        self.dff = self.__config__.d_ff
        self.num_layer = self.__config__.layers
        self.vocab_size = self.__config__.vocab_size
        self.max_seq_len = self.__config__.max_seq_len
        self.dropout = self.__config__.dropout
        self.learning_rate = self.__config__.learning_rate
        self.epochs = self.__config__.epochs
        self.batch_size = self.__config__.batch_size
        self.loadcheckpoint = loadcheckpoint
        self.lora_training = lora_train
        self.__dataset__ = FineTuneDataProcessing(self.__config__.fine_tine_data_path,self.max_seq_len)
    
    def train(self,device,savepath):
        dataloader = DataLoader(self.__dataset__,self.__config__.batch_size,shuffle=True,collate_fn=collate)
        model = AlphaTransformer(self.embed_dim,self.dff,self.num_layer,self.vocab_size,self.max_seq_len,self.eps,self.query_num_head,self.kv_num_head,self.dropout,lora_training=True,flash_attn=False).to(device)
        model.load_state_dict(torch.load(self.__config__.model_path,map_location=device))
        
        #Remaining:- Freezing unnecessary weights in the model of LoRA(Low Rank Adaptation)
        optimizer = AdamW(model.parameters(),self.learning_rate)
        crossentropy = nn.CrossEntropyLoss(ignore_index=-100)
        scaler = GradScaler()
        
        for epoch in tqdm(range(self.epochs)):
            for inputs_ids,targets_ids,attention_mask_ in tqdm(dataloader):
                inputs,targets,attention_mask = inputs_ids.to(device),targets_ids.to(device),attention_mask_.to(device)
                optimizer.zero_grad()
                with autocast(device_type=device):
                    outputs = model(inputs,attention_mask)
                    loss = crossentropy(outputs.view(-1,self.vocab_size),targets.view(-1))
                    
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
            print(f"epoch: {epoch+1}/{self.epochs} loss: {loss.item(): .4f}")
            self.save_checkpoint(model,optimizer,epoch+1,self.__config__.checkpoint_path)
        torch.save(model.state_dict(),os.path.join(savepath,'fine_tune_alpha.pth'))
        print("Fine Tuned Model Saved")
        