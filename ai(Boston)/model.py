import torch
from torch import nn

class LinearRegressionModel(nn.Module):
    """
    线性回归模型
    波士顿房价数据集有13个特征，输出1个值（房价）
    """
    def __init__(self, input_dim=13, output_dim=1):
        """
        初始化模型
        Args:
            input_dim: 输入特征维度（波士顿房价有13个特征）
            output_dim: 输出维度（房价预测值）
        """
        super().__init__()
        
        # 线性层（全连接层）
        self.linear = nn.Linear(input_dim, output_dim)
        
        # 注意：线性回归不需要激活函数，因为我们要预测连续值
        # 也不需要Softmax，因为这不是分类问题
        
    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入特征，形状为 (batch_size, input_dim)
        Returns:
            预测值，形状为 (batch_size, output_dim)
        """
        # 线性变换: y = Wx + b
        output = self.linear(x)
        return output
