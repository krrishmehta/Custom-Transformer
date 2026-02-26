import json
import torch
from torch.utils.data import Dataset
import tqdm
import numpy as np
import pandas as pd

class EncodeDecode:
    def __init__(self):
        with open(r"Transformer\vocabulary.json",'r') as json_file:
            self.__data = json.load(json_file)
            
        self.__id_to_bpe = {key:value for value , key in self.__data.items()}
        self.__bpe_to_id = {key:value for key,value in self.__data.items()}

    def __encode_word_(self,word:str):
        id = []
        start = 0
        while start<len(word):
            end = len(word)
            found = False
            while end > start and not found:
                subword = word[start:end]
                if subword in self.__bpe_to_id:
                    id.append(self.__bpe_to_id[subword])
                    found = True
                    start = end
                else:
                    end -= 1

            if not found:
                try:
                    id.append(self.__bpe_to_id[word[start]])
                    start += 1
                except:
                    start += 1
                    
        id.append(self.__bpe_to_id[' '])
        return id
    
    def __decode_id_(self,ids):
        words = []
        for i in ids:
            words.append(self.__id_to_bpe[i])

        joined = ''.join(word for word in words)

        if "</w>" in joined:
            joined = joined.replace("</w>",'')
        return joined
    
    def encode(self,text:str):
        words = text.split()
        ids = list()
        tokens = list()

        for word in words:
            ids.append(self.__encode_word_(word+"</w>"))
            
        for id in ids:
            for i in id:
                tokens.append(i)
                
        return tokens
    
    def decode(self,tokens:list):
        return self.__decode_id_(tokens)
    
    def create_seq_len(self,tokens:list,seq_len:int):
        seq_len_chunk = list()
        for i in range(0, len(tokens), seq_len):
            chunk = tokens[i:i+seq_len+1]
            if len(chunk) == seq_len+1:
                seq_len_chunk.append(chunk)
        return seq_len_chunk
    
    def save_tokens(self,tokens):
        np.save('tokens.npy',np.array(tokens,dtype=np.int16))
        print("Tokens Saved")
        
    def token_to_id(self,token):
        return self.__bpe_to_id[token]



class TextDataset(Dataset):
    def __init__(self,chunks):
        self.chunks = chunks
        
    def __len__(self):
        return len(self.chunks)
    
    def __getitem__(self,idx):
        chunk = self.chunks[idx]
        input_ids = torch.tensor(chunk[:-1],dtype=torch.long)
        target_ids = torch.tensor(chunk[1:],dtype=torch.long)
        
        return input_ids,target_ids
    
class FineTuneDataProcessing(Dataset):
    def __init__(self,path,max_seq_len=512):
        self.path = path
        self.samples = []
    
        with open(self.path,'r') as file:
            data = json.load(file)
        
        for line in tqdm.tqdm(data):
            text = f'[BOS] {line[0]['prompt']} [SEP] {line[0]['response']} [EOS]'
            preprocessing = EncodeDecode()
            tokens = preprocessing.encode(text)[:max_seq_len]
            self.samples.append(tokens)
        
    def __len__(self):
        return len(self.samples)

    def __getitem__(self,idx):
        x = self.samples[idx]
        input_ids = torch.tensor(x[:-1],dtype=torch.long)
        target_ids = torch.tensor(x[1:],dtype=torch.long)
        
        return input_ids,target_ids
        