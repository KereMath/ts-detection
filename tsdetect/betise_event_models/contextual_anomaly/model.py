from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

class CNNBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(2,32,7,padding=3),nn.GELU())
        self.rnn=nn.LSTM(32,48,batch_first=True,bidirectional=True)
        self.head=nn.Linear(96,3)

    def forward(self,x,lengths):
        h=self.conv(x.transpose(1,2)).transpose(1,2)
        seq=pack_padded_sequence(h,lengths,batch_first=True,enforce_sorted=False)
        out,_=self.rnn(seq)
        h,_=pad_packed_sequence(out,batch_first=True)
        return self.head(h)


Model = CNNBiLSTM
