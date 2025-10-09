import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import re
import random
from collections import Counter
import jieba  # 中文分词库

# 设置随机种子确保结果可复现
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

set_seed()

# 中文文本预处理函数
def preprocess_text(text):
    # 移除特殊字符
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
    # 使用jieba进行中文分词
    words = jieba.cut(text)
    return list(words)

# 构建词汇表
def build_vocab(texts, max_size=10000, min_freq=2):
    counter = Counter()
    for text in texts:
        counter.update(text)
    
    # 过滤低频词
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word, freq in counter.most_common(max_size - 2):
        if freq >= min_freq:
            vocab[word] = len(vocab)
    
    return vocab

# 将文本转换为数字序列
def text_to_sequence(text, vocab, max_len=100):
    sequence = [vocab.get(word, vocab['<UNK>']) for word in text]
    # 截断或填充
    if len(sequence) < max_len:
        sequence += [vocab['<PAD>']] * (max_len - len(sequence))
    else:
        sequence = sequence[:max_len]
    return sequence

# 情感分析数据集类
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=100):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # 预处理文本
        processed_text = preprocess_text(text)
        # 转换为序列
        sequence = text_to_sequence(processed_text, self.vocab, self.max_len)
        
        # 确保标签为float32类型
        return torch.tensor(sequence), torch.tensor(label, dtype=torch.float32)

# LSTM情感分析模型
class LSTMSentimentAnalysis(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, 
                 bidirectional, dropout, pad_idx):
        super().__init__()
        
        # 嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        
        # LSTM层
        self.lstm = nn.LSTM(embedding_dim, 
                           hidden_dim, 
                           num_layers=n_layers, 
                           bidirectional=bidirectional, 
                           dropout=dropout if n_layers > 1 else 0,
                           batch_first=True)
        
        # 全连接层
        self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, output_dim)
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, text):
        # text: [batch size, seq len]
        
        # 嵌入
        embedded = self.dropout(self.embedding(text))
        # embedded: [batch size, seq len, embedding dim]
        
        # LSTM
        outputs, (hidden, cell) = self.lstm(embedded)
        # outputs: [batch size, seq len, hidden dim * num directions]
        # hidden: [num layers * num directions, batch size, hidden dim]
        
        # 拼接最后一层的前向和后向隐藏状态
        if self.lstm.bidirectional:
            hidden = self.dropout(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1))
        else:
            hidden = self.dropout(hidden[-1,:,:])
        # hidden: [batch size, hidden dim * num directions]
        
        # 输出层
        return self.fc(hidden)

# 训练函数
def train(model, iterator, optimizer, criterion, device):
    epoch_loss = 0
    epoch_acc = 0
    
    model.train()
    
    for batch in iterator:
        optimizer.zero_grad()
        
        text, labels = batch
        text, labels = text.to(device), labels.to(device)
        
        predictions = model(text).squeeze(1)
        
        loss = criterion(predictions, labels)
        
        acc = binary_accuracy(predictions, labels)
        
        loss.backward()
        
        optimizer.step()
        
        epoch_loss += loss.item()
        epoch_acc += acc.item()
    
    return epoch_loss / len(iterator), epoch_acc / len(iterator)

# 评估函数
def evaluate(model, iterator, criterion, device):
    epoch_loss = 0
    epoch_acc = 0
    
    model.eval()
    
    with torch.no_grad():
        for batch in iterator:
            text, labels = batch
            text, labels = text.to(device), labels.to(device)
            
            predictions = model(text).squeeze(1)
            
            loss = criterion(predictions, labels)
            
            acc = binary_accuracy(predictions, labels)
            
            epoch_loss += loss.item()
            epoch_acc += acc.item()
    
    return epoch_loss / len(iterator), epoch_acc / len(iterator)

# 计算准确率
def binary_accuracy(preds, y):
    rounded_preds = torch.round(torch.sigmoid(preds))
    correct = (rounded_preds == y).float()
    acc = correct.sum() / len(correct)
    return acc

# 预测函数
def predict_sentiment(model, sentence, vocab, max_len=100, device='cpu'):
    model.eval()
    
    # 预处理
    processed_sentence = preprocess_text(sentence)
    # 转换为序列
    sequence = text_to_sequence(processed_sentence, vocab, max_len)
    
    # 转换为张量
    tensor = torch.tensor(sequence).unsqueeze(0).to(device)
    
    # 预测
    prediction = torch.sigmoid(model(tensor))
    
    return prediction.item()

# 主函数：训练和评估模型
def main():
    # 中文示例数据
    train_texts = [
        "这部电影太棒了！我非常喜欢，强烈推荐给大家。",
        "这部电影太糟糕了。我讨厌它，不会推荐给任何人。",
        "演技不错，但剧情很无聊。总体来说，这是一部普通的电影。",
        "我喜欢这部电影！故事很吸引人，角色塑造得很好。",
        "这是我看过的最烂的电影。剧情混乱，演技也很差。"
    ]
    
    train_labels = [1, 0, 0, 1, 0]  # 1表示正面情感，0表示负面情感
    
    # 构建词汇表
    vocab = build_vocab([preprocess_text(text) for text in train_texts])
    
    # 创建数据集和数据加载器
    train_dataset = SentimentDataset(train_texts, train_labels, vocab)
    train_iterator = DataLoader(train_dataset, batch_size=2, shuffle=True)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 初始化模型
    model = LSTMSentimentAnalysis(
        vocab_size=len(vocab),
        embedding_dim=100,
        hidden_dim=256,
        output_dim=1,
        n_layers=2,
        bidirectional=True,
        dropout=0.5,
        pad_idx=vocab['<PAD>']
    )
    
    model = model.to(device)
    
    # 初始化优化器和损失函数
    optimizer = optim.Adam(model.parameters())
    criterion = nn.BCEWithLogitsLoss()
    
    # 训练模型
    N_EPOCHS = 5
    
    for epoch in range(N_EPOCHS):
        train_loss, train_acc = train(model, train_iterator, optimizer, criterion, device)
        print(f'轮次: {epoch+1:02}')
        print(f'\t训练损失: {train_loss:.3f} | 训练准确率: {train_acc*100:.2f}%')
    
    # 保存模型
    torch.save(model.state_dict(), 'lstm_sentiment_model_chinese.pt')
    
    # 测试模型
    test_sentence = "这部电影太精彩了！我全程投入，非常喜欢。"
    sentiment = predict_sentiment(model, test_sentence, vocab, device=device)
    print(f"情感分数: {sentiment:.4f}")
    print(f"预测结果: {'正面' if sentiment > 0.5 else '负面'}")

if __name__ == "__main__":
    main()