import torch # 张量操作，矩阵乘法
import torch.nn as nn # 神经网络，激活函数
import math
import copy
# nn.Module是Pytorch中所有神经网络的基础类，这里继承之后这个类就具有神经网络模块相关的功能
# 经典继承写法 class 子类(父类):
#                def __init__(self,...):
#                    super().__init__()
class MultiHeadAttention(nn.Module):
    def __init__(self,d_model,num_heads):
        super(MultiHeadAttention,self).__init__()
        # 要将512维向量平均分给8个注意力头，必须整除
        assert d_model % num_heads == 0,"d_model必须被num_heads整除"
        self.d_model = d_model
        self.num_heads = num_heads
        # /浮点除法 //向下取整
        self.d_k = d_model//num_heads
        # Shift+Alt+Down 复制当前行
        # 全连接层,定义 QKV 的线性变换,从d_model到d_model
        # 数学上是一次线性变换:创建一个nn.Linear层对象,内部持有可学习的权重矩阵W_q和偏置b_q,但是没有输入原始词向量
        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)
        self.W_o = nn.Linear(d_model,d_model)
    
    def scaled_dot_product_attention(self,Q,K,V,mask = None):
        # 0代表第一,-1代表最后第一,-2倒数第二
        # matmul 矩阵乘法,transpose把矩阵最后两行换一个位置,这里只会对最后两个维度做乘法
        attn_scores = torch.matmul(Q,K.transpose(-2,-1))/math.sqrt(self.d_k)
        if mask is not None:
            # 将掩码中为0的位置设置一个非常小的负数，这样softmax之后会接近0
            attn_scores = attn_scores.masked_fill(mask==0,-1e9)
        attn_probs = torch.softmax(attn_scores,dim=-1)    
        output = torch.matmul(attn_probs,V)
        return output
    
    def split_heads(self,x):
        # batch 序列数，seq 序列中的 tokens数，d_model token中的向量维数
        batch_size,seq_length,d_model = x.size()
        # view 重新组织张量形状，这里拆分了最后一个维度;然后进行交换
        # 每个头和其他所有词的、同一个头的 K 做乘法
        return x.view(batch_size,seq_length,self.num_heads,self.d_k).transpose(1,2)
    
    def combine_heads(self,x):
        batch_size,num_heads,seq_lenght,d_k = x.size() 
        # contiguous() 按当前逻辑形状重新排布内存，把数据实际复制成连续存储
        return x.transpose(1,2).contiguous().view(batch_size,seq_lenght,self.d_model)

    def forward(self,Q,K,V,mask = None):
        Q = self.split_heads(self.W_q(Q))
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))

        attn_output = self.scaled_dot_product_attention(Q,K,V,mask)
        # W_o 用于学习如何融合来自不同注意力头的信息
        output = self.W_o(self.combine_heads(attn_output))
        return output

class PositionWiseFeedForward(nn.Module):
    """
    用FNN对单个token内部进行加工
    """
    def __init__(self,d_model,d_ff,dropout = 0.1):
        super(PositionWiseFeedForward,self).__init__()
        self.linear1 = nn.Linear(d_model,d_ff)
        # 训练时随机将部分激活值置零，并对保留的激活值进行相应缩放，以起到正则化作用。
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff,d_model)
        # 引入非线性函数relu，让网络有能力分段地、组合地逼近复杂函数
        self.relu = nn.ReLU()

    def forward(self,x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x

class PositionalEncoding(nn.Module):
    """
    为输入序列词嵌入向量 添加位置编码
    """
    # 采用 参数名:类型=默认值 的方式传参
    def __init__(self,d_model:int,dropout:float = 0.1,max_len:int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        # 张量就是多维数组，0维是标量，1维是向量，2维是矩阵，高维就是多维数组
        # arange 生成从0到max_len的一维张量,unsqueeze(n)表示在第n维插入一个大小为1的新维度
        position = torch.arange(max_len).unsqueeze(1)
        # 对应的就是位置编码公式中乘在 pos 上的频率系数;这里arange生成0到d_model,步长为2的张量序列
        div_term = torch.exp(torch.arange(0,d_model,2)*(-math.log(10000.0)/d_model))
        # 创建位置编码矩阵，全部填0
        pe = torch.zeros(max_len,d_model)
        # Python的切片语法,这里:代表所有行,0::2表示从第0列开始每两列取一次,就是偶数列
        # 利用广播机制:维度低的维自动往高的维复制,比如(100,1)*(256,)
        # 自动扩张张量形状完成逐元素计算,从最后一维往前对齐,1对256所以复制成256,再是100对滚木,所以生成100
        pe[:,0::2]=torch.sin(position*div_term)
        pe[:,1::2]=torch.cos(position*div_term)
        # 注册为buffer,不会参与梯度更新,但是会随着GPU移动
        self.register_buffer('pe',pe.unsqueeze(0))
    def forward(self,x:torch.Tensor)->torch.Tensor:
        # 这样一个词本身就有本身的语义和位置信息
        x = x+self.pe[:,:x.size(1)]   
        return self.dropout(x)

class EncoderLayer(nn.Module):
    def __init__(self,d_model,num_heads,d_ff,dropout):
        super(EncoderLayer,self).__init__()    
        self.self_attn = MultiHeadAttention(d_model,num_heads)
        self.feed_forward = PositionWiseFeedForward(d_model,d_ff,dropout)
        # LayerNorm 对每个 Token 的特征维度进行归一化,对每个位置的 512 个数值独立计算均值和方差
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x,mask):
        attn_output = self.self_attn(x,x,x,mask)
        # 参差连接 x+self.dropout(attn_output)
        x = self.norm1(x+self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x+self.dropout(ff_output))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super(DecoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        attn_output = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))        
        # 交叉注意力：用解码器当前位置的 Query，去和编码器所有位置的 Key 做点积，算出该关注源序列的哪些词，再加权编码器的 Value。
        cross_attn_output = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout(cross_attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))        
        return x

class Encoder(nn.Module):
    def __init__(self,vocab_size,d_model,num_layers,num_heads,d_ff,dropout,max_len):    
        super(Encoder,self).__init__()
        self.embedding = nn.Embedding(vocab_size,d_model)
        self.pos_encoder = PositionalEncoding(d_model,dropout,max_len)
        # 创建6个独立的编码器层
        self.layers = nn.ModuleList([EncoderLayer(d_model,num_heads,d_ff,dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self,x,mask):
        x = self.embedding(x)
        x = self.pos_encoder(x)
        for layer in self.layers:
            x = layer(x,mask)
        return self.norm(x)

class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, dropout, max_len):
        super(Decoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        x = self.embedding(x)
        x = self.pos_encoder(x)
        for layer in self.layers:
            # 额外接收,encoder_output用于交叉注意力,src_mask 避免读取源序列的填充位置 tgt_mask 避免读取未来目标词和目标填充位置。
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)

class Transformer(nn.Module):
    def __init__(self,src_vocab_size,tgt_vocab_size,d_model,num_layers,num_heads,d_ff,dropout,max_len=5000):        
        super(Transformer,self).__init__()
        self.encoder=Encoder(src_vocab_size,d_model,num_layers,num_heads,d_ff,dropout,max_len)
        self.decoder=Decoder(tgt_vocab_size,d_model,num_layers,num_heads,d_ff,dropout,max_len)
        # 输出层,将512维向量特征映射为5000个词的得分
        self.final_linear = nn.Linear(d_model,tgt_vocab_size)

    def generate_mask(self,src,tgt):
        # 利用填充掩码(假如一个batch中两句话长度不一样无法形成规则的二维向量,所以扩展短的往空的地方填0)
        # src!=0 是把src这个张量进行逐元素判断是否为零,为0则返回False,不为0返回True
        src_mask = (src!=0).unsqueeze(1).unsqueeze(2)
        tgt_pad_mask = (tgt!=0).unsqueeze(1).unsqueeze(2)
        # 利用因果掩码,让模型在处理低i个token的时候看不到后面的token,size(1)返回第一维的长度
        tgt_len = tgt.size(1)
        # tril 是提取下三角矩阵
        tgt_sub_mask = torch.tril(torch.ones((tgt_len,tgt_len),device= src.device)).bool()
        tgt_mask = tgt_pad_mask & tgt_sub_mask
        return src_mask,tgt_mask

    def forward(self,src,tgt):
        src_mask,tgt_mask = self.generate_mask(src,tgt)
        encoder_output = self.encoder(src,src_mask)
        decoder_output = self.decoder(tgt,encoder_output,src_mask,tgt_mask)
        output = self.final_linear(decoder_output)
        return output
if __name__ == "__main__":
    # 定义超参数
    # 源语言词汇表大小
    src_vocab_size = 5000
    # 目标语言词汇表大小
    tgt_vocab_size = 5000
    # 模型中每个向量的维度
    d_model = 512
    # 编码器解码器各自堆叠层数
    num_layers = 6
    # 注意力头数
    num_heads = 8
    # 神经网络中间层维度
    d_ff = 2048
    # 训练时随机丢弃激活值的概率
    dropout = 0.1
    # 预先生成的位置编码长度
    max_len = 100

    model = Transformer(src_vocab_size,tgt_vocab_size,d_model,num_layers,num_heads,d_ff,dropout,max_len)
    src = torch.randint(1,src_vocab_size,(2,10))
    tgt = torch.randint(1,tgt_vocab_size,(2,12))
    output = model(src,tgt)
    print("模型输出的形状:",output.shape)