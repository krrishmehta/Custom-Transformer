from GPT_Transformer import AlphaTransformer
import torch
from collections import OrderedDict

layers = 8
d_model = 512
vocab_size = 32101
max_seq_len = 1024
d_ff = 2048
dropout = 0.1
learning_rate = 3e-4
num_heads = 8
epochs = 2
batch_size = 16
model_path = 'alpha.pth'
checkpoint_path = 'checkpoints.pth'
load_checkpoint_path = 'checkpoints.pth'
fine_tine_data_path = 'conversation.json'

new_state_dict = OrderedDict()

model = AlphaTransformer(d_model,num_heads,d_ff,layers,vocab_size,max_seq_len,dropout).to('cpu')
checkpoint = torch.load('checkpoint.pth',map_location='cpu')

for k,v in checkpoint['model'].items():
    new_key = k.replace("module.","")
    new_state_dict[new_key] = v
    
model.load_state_dict(new_state_dict)
torch.save(model.state_dict(),'1.5gbmodel.pth')
print("Model Saved")