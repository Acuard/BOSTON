import torch
from torch.utils.tensorboard import SummaryWriter
import os
import time
from datetime import datetime

from data_loader import get_data_loaders
from model import LinearRegressionModel

class BostonHousingTrainer:
    """波士顿房价训练器"""
    def __init__(self, model_name="linear", batch_size=32, learning_rate=0.001):
        """
        初始化训练器
        Args:
            model_name: 模型名称 ('linear' 或 'multi')
            batch_size: 批量大小
            learning_rate: 学习率
        """
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.model_name = model_name
        
        # 设置设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")
        
        # 创建目录
        self.create_directories()
        
        # 初始化TensorBoard
        log_dir = f"logs/{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.writer = SummaryWriter(log_dir=log_dir)
        
        # 加载数据
        self.train_loader, self.test_loader, self.scaler_X, self.scaler_y = get_data_loaders(batch_size)
        
        # 初始化模型
        self.model = self.create_model()
        self.model.to(self.device)
        
        # 损失函数和优化器
        self.criterion = torch.nn.MSELoss()  # 均方误差损失，用于回归问题
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        
        # 训练状态
        self.best_loss = float('inf')
        self.train_losses = []
        self.test_losses = []
        
    def create_directories(self):
        """创建必要的目录"""
        directories = ["models", "logs", "results"]
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
                print(f"创建目录: {directory}")
    
    def create_model(self):
        """创建模型"""
        if self.model_name == "linear":
            model = LinearRegressionModel()
            print("使用线性回归模型")
        elif self.model_name == "multi":
            model = MultiLayerRegressionModel()
            print("使用多层回归模型")
        else:
            raise ValueError(f"未知模型名称: {self.model_name}")
        return model
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        
        for batch_idx, (features, targets) in enumerate(self.train_loader):
            # 移动到设备
            features = features.to(self.device)
            targets = targets.to(self.device)
            
            # 前向传播
            outputs = self.model(features)
            loss = self.criterion(outputs, targets)
            
            # 反向传播和优化
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 统计
            batch_size = features.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            
            # 每10个batch打印一次
            if (batch_idx + 1) % 10 == 0:
                print(f'Epoch: {epoch+1:03d}/{self.epochs:03d} | '
                      f'Batch: {batch_idx+1:03d}/{len(self.train_loader):03d} | '
                      f'Loss: {loss.item():.6f}')
        
        avg_loss = total_loss / total_samples
        return avg_loss
    
    def evaluate(self):
        """评估模型"""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for features, targets in self.test_loader:
                features = features.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(features)
                loss = self.criterion(outputs, targets)
                
                batch_size = features.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size
        
        avg_loss = total_loss / total_samples
        return avg_loss
    
    def train(self, epochs=100):
        """训练模型"""
        self.epochs = epochs
        print(f"\n开始训练，总epoch数: {epochs}")
        print(f"训练集大小: {len(self.train_loader.dataset)}")
        print(f"测试集大小: {len(self.test_loader.dataset)}")
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # 训练
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            # 评估
            test_loss = self.evaluate()
            self.test_losses.append(test_loss)
            
            # 学习率调度
            self.scheduler.step(test_loss)
            
            # 记录到TensorBoard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/test', test_loss, epoch)
            self.writer.add_scalar('Learning Rate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # 打印epoch结果
            epoch_time = time.time() - start_time
            print(f'\nEpoch: {epoch+1:03d}/{epochs:03d} | '
                  f'Train Loss: {train_loss:.6f} | '
                  f'Test Loss: {test_loss:.6f} | '
                  f'Time: {epoch_time:.2f}s')
            print('-' * 60)
            
            # 保存最佳模型
            if test_loss < self.best_loss:
                self.best_loss = test_loss
                self.save_model(f"models/best_model_{self.model_name}.pth")
                print(f"保存最佳模型，测试损失: {test_loss:.6f}")
            
            # 每10个epoch保存一次检查点
            if (epoch + 1) % 10 == 0:
                self.save_model(f"models/checkpoint_{self.model_name}_epoch{epoch+1}.pth")
        
        # 训练完成
        self.writer.close()
        print(f"\n训练完成！最佳测试损失: {self.best_loss:.6f}")
        
        # 保存最终模型
        self.save_model(f"models/final_model_{self.model_name}.pth")
        
        # 绘制损失曲线
        self.plot_losses()
    
    def save_model(self, path):
        """保存模型"""
        torch.save({
            'epoch': len(self.train_losses),
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'test_losses': self.test_losses,
            'best_loss': self.best_loss,
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'model_name': self.model_name
        }, path)
    
    def plot_losses(self):
        """绘制损失曲线"""
        try:
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(10, 6))
            plt.plot(self.train_losses, label='Train Loss', linewidth=2)
            plt.plot(self.test_losses, label='Test Loss', linewidth=2)
            plt.xlabel('Epoch')
            plt.ylabel('Loss (MSE)')
            plt.title(f'Training and Test Loss ({self.model_name} model)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 保存图像
            plt.savefig(f'results/loss_curve_{self.model_name}.png', dpi=300, bbox_inches='tight')
            plt.show()
            print(f"损失曲线已保存到: results/loss_curve_{self.model_name}.png")
            
        except ImportError:
            print("Matplotlib未安装，无法绘制损失曲线。请安装: pip install matplotlib")
    
    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint['train_losses']
        self.test_losses = checkpoint['test_losses']
        self.best_loss = checkpoint['best_loss']
        print(f"从 {path} 加载模型，训练到第 {checkpoint['epoch']} 个epoch")


def main():
    """主函数"""
    # 超参数设置
    config = {
        'model_name': 'linear',  # 'linear' 或 'multi'
        'batch_size': 32,
        'learning_rate': 0.001,
        'epochs': 100
    }
    
    print("=" * 60)
    print("波士顿房价预测 - 训练脚本")
    print("=" * 60)
    
    # 创建训练器
    trainer = BostonHousingTrainer(
        model_name=config['model_name'],
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate']
    )
    
    # 开始训练
    trainer.train(epochs=config['epochs'])
    
    print("\n训练配置:")
    for key, value in config.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()