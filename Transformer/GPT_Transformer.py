import torch
import torch.nn as nn
import torch.nn.functional as F

class InputEmbedding(nn.Module):
    def __init__(self,embed_dim:int,vocab_size:int):
        super(InputEmbedding,self).__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size,embed_dim)
        
    def forward(self,x):
        return self.embedding(x)*torch.sqrt(torch.tensor(self.embed_dim))
  

class RoPE(nn.Module):
    def __init__(self,max_seq_len:int,embed_dim:int):
        super(RoPE,self).__init__()
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        
        pos = torch.arange(0,max_seq_len,dtype=torch.float).unsqueeze(1)
        theta_i = torch.arange(0,embed_dim//2,dtype=torch.float)
        theta = 1.0/(10000**((2*theta_i)/embed_dim)).float()
        self.theta_angle = pos*theta
        
        cos_cache = self.theta_angle.cos()
        sin_cache = self.theta_angle.sin()
        self.cos_cache: torch.Tensor
        self.sin_cache: torch.Tensor
        self.register_buffer('cos_cache',cos_cache)
        self.register_buffer('sin_cache',sin_cache)
        
    def forward(self,x:torch.Tensor):
        B,H,T,E = x.shape
        
        assert E==self.embed_dim, "Embedding dim mismatch"
        assert E%2==0,"Embedding dim must be even"
        
        x = x.view(B,H,T,E//2,2)
        x_real,x_imag = x[...,0],x[...,1]
        cos_cache = self.cos_cache
        sin_cache = self.sin_cache
        cos_cache = cos_cache[:T].unsqueeze(0).unsqueeze(0)
        sin_cache = sin_cache[:T].unsqueeze(0).unsqueeze(0)
        x_rope_real = x_real*cos_cache - x_imag*sin_cache
        x_rope_imag = x_real*sin_cache + x_imag*cos_cache
        x_rope = torch.stack([x_rope_real,x_rope_imag],dim=-1)
        return x_rope.view(B,H,T,E)
    
    
class LoRA(nn.Module):
    def __init__(self,r:int,alpha:int,in_feature:int,out_feature:int):
        super(LoRA,self).__init__()
        self.rank = r
        self.alpha = alpha
        
        self.weights = nn.Linear(in_feature,out_feature)
        self.weights.requires_grad_(False)
        
        self.scaling = alpha/r
        
        self.A = nn.Linear(in_feature,r,bias=False)
        self.B = nn.Linear(r,out_feature,bias=False)
        
    def forward(self,x):
        return self.weights(x)+self.scaling*self.B(self.A(x))
    

class GroupedQueryAttention(nn.Module):
    def __init__(self, embed_dim: int, query_num_head: int, key_value_num_head: int, max_seq_len: int,
                 lora_training: bool = False, flash_attn: bool = False):
        super(GroupedQueryAttention, self).__init__()

        self.embed_dim = embed_dim
        self.query_num_head = query_num_head
        self.key_value_num_head = key_value_num_head
        self.max_seq_len = max_seq_len
        self.flash_attn = flash_attn
        self.lora_training = lora_training

        # Ensure correct divisibility
        assert embed_dim % query_num_head == 0, "embed_dim must be divisible by query_num_head"
        assert query_num_head % key_value_num_head == 0, "query_num_head must be divisible by key_value_num_head"

        self.head_dim = embed_dim // query_num_head  # same for all heads

        # Linear projections
        self.W_Q = nn.Linear(embed_dim, embed_dim)
        self.W_K = nn.Linear(embed_dim, self.head_dim * key_value_num_head)
        self.W_V = nn.Linear(embed_dim, self.head_dim * key_value_num_head)
        self.W_O = nn.Linear(embed_dim, embed_dim)

        if self.lora_training:
            self.W_Q = LoRA(8, 16, embed_dim, embed_dim)
            self.W_V = LoRA(8, 16, embed_dim, self.head_dim * key_value_num_head)

        self.rope_q = RoPE(max_seq_len, self.head_dim)
        self.rope_k = RoPE(max_seq_len, self.head_dim)

    def forward(self, x, attention_mask=None):
        B, T, _ = x.shape

        # Project input
        Q = self.W_Q(x).view(B, T, self.query_num_head, self.head_dim).transpose(1, 2)  # [B, q_heads, T, D]
        K = self.W_K(x).view(B, T, self.key_value_num_head, self.head_dim).transpose(1, 2)  # [B, kv_heads, T, D]
        V = self.W_V(x).view(B, T, self.key_value_num_head, self.head_dim).transpose(1, 2)  # [B, kv_heads, T, D]

        # Repeat K and V heads to match Q heads
        repeat_factor = self.query_num_head // self.key_value_num_head
        K = K.repeat_interleave(repeat_factor, dim=1)  # [B, q_heads, T, D]
        V = V.repeat_interleave(repeat_factor, dim=1)  # [B, q_heads, T, D]

        # Apply rotary positional encoding
        Q = self.rope_q(Q)
        K = self.rope_k(K)

        # Attention computation
        attn_scores = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)  # [B, q_heads, T, T]

        # Causal mask
        causal_mask = torch.triu(torch.ones(T, T, device=x.device) * float('-inf'), diagonal=1)
        attn_scores = attn_scores + causal_mask.unsqueeze(0).unsqueeze(0)

        # Padding mask (if provided)
        if attention_mask is not None:
            pad_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            attn_scores = attn_scores.masked_fill(pad_mask, float('-inf'))

        # Softmax and context
        attn = F.softmax(attn_scores, dim=-1)
        context = attn @ V  # [B, q_heads, T, D]
        context = context.transpose(1, 2).contiguous().view(B, T, self.embed_dim)  # [B, T, embed_dim]
        output = self.W_O(context)
        return output

    
class RMSNorm(nn.Module):
    def __init__(self,embed_dim:int,eps:float=1e-6):
        super(RMSNorm,self).__init__()
        self.embed_dim = embed_dim
        self.eps = eps
        self.learning_param = nn.Parameter(torch.ones(embed_dim))
        
    def forward(self,x):
        rms = torch.sqrt(torch.mean(x**2,dim=-1,keepdim=True)+self.eps)
        rmsnorm = (x/rms)*self.learning_param
        return rmsnorm
    
    
class SwiGLU(nn.Module):
    def forward(self,x):
        x1,x2 = torch.chunk(x,chunks=2,dim=-1)
        swiglu = F.silu(x1)*x2
        return swiglu
        
    
class ResidualConnection(nn.Module):
    def __init__(self,embed_dim:int,dff:int,dropout:float=0.1):
        super(ResidualConnection,self).__init__()
        self.embed_dim = embed_dim
        self.dff = dff
        
        self.layer1 = nn.Linear(embed_dim,dff)
        self.gelu = SwiGLU()
        self.layer2 = nn.Linear(dff//2,embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self,x):
        x = self.layer2(self.dropout(self.gelu(self.layer1(x))))
        print(x.shape)
        return x
    

class AlphaDecoderBlock(nn.Module):
    def __init__(self,
                 embed_dim:int,
                 dff:int,
                 dropout:float,
                 query_num_head:int,
                 kv_num_head:int,
                 max_seq_len:int,
                 eps:float,
                 flash_attn:bool=True,
                 lora_training:bool=False):
        
        super(AlphaDecoderBlock,self).__init__()
        self.embed_dim = embed_dim
        self.dff = dff
        self.drop = dropout
        self.lora_training = lora_training
        self.query_num_head = query_num_head
        self.kv_num_head = kv_num_head
        self.max_seq_len = max_seq_len
        self.flash_attn = flash_attn
        self.eps = eps
        
        self.grouped_query_attn = GroupedQueryAttention(embed_dim,query_num_head,kv_num_head,max_seq_len,lora_training,flash_attn)
        self.rms_norm1 = RMSNorm(embed_dim,eps)
        self.feed_forward = ResidualConnection(embed_dim,dff,dropout)
        self.rms_norm2 = RMSNorm(embed_dim,eps)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self,x,attention_mask=None):
        x = x + self.dropout(self.grouped_query_attn(self.rms_norm1(x),attention_mask))
        x = x + self.dropout(self.feed_forward(self.rms_norm2(x)))
        return x
    

class AlphaTransformer(nn.Module):
    def __init__(self,
                 embed_dim:int,
                 dff:int,
                 num_layer:int,
                 vocab_size:int,
                 max_seq_len:int,
                 eps:float,
                 query_num_head:int,
                 kv_num_head:int,
                 dropout:float=0.1,
                 lora_training:bool=False,flash_attn:bool=True):
        
        super(AlphaTransformer,self).__init__()
        self.embed_dim = embed_dim
        self.dff = dff
        self.num_layer = num_layer
        self.drop = dropout
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.lora_training = lora_training
        self.flash_attn = flash_attn
        self.eps = eps
        
        self.embedding = InputEmbedding(embed_dim,vocab_size)
        self.layers = nn.ModuleList([AlphaDecoderBlock(embed_dim,dff,dropout,query_num_head,kv_num_head,max_seq_len,eps,flash_attn,lora_training) for _ in range(num_layer)])
        self.layernorm = RMSNorm(embed_dim,eps)
        self.linear = nn.Linear(embed_dim,vocab_size)
        
    def forward(self,x,attention_mask=None):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x,attention_mask)
        
        x = self.layernorm(x)
        logits = self.linear(x)
        return logits