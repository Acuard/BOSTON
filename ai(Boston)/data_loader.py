# data_loader_fixed.py
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

class BostonHousingDataset(Dataset):
    """波士顿房价数据集（修复版本）"""
    def __init__(self, train=True, scaler_X=None, scaler_y=None):
        """
        初始化数据集
        Args:
            train: 是否为训练集
            scaler_X: 特征标准化器（如果为None，则创建新的）
            scaler_y: 目标值标准化器（如果为None，则创建新的）
        """
        super().__init__()
        
        np.random.seed(42)
        
        # 波士顿房价的13个特征（生成模拟数据）
        n_samples = 506
        n_features = 13
        
        # 生成特征（基于真实数据的大致范围）
        X = np.zeros((n_samples, n_features))
        
        # 特征1: CRIM - 城镇人均犯罪率 (0-89)
        X[:, 0] = np.random.exponential(3, n_samples)
        
        # 特征2: ZN - 住宅用地比例 (0-100)
        X[:, 1] = np.random.beta(2, 5, n_samples) * 100
        
        # 特征3: INDUS - 非零售业务比例 (0-28)
        X[:, 2] = np.random.uniform(0, 28, n_samples)
        
        # 特征4: CHAS - 查尔斯河虚拟变量 (0或1)
        X[:, 3] = np.random.binomial(1, 0.07, n_samples)
        
        # 特征5: NOX - 一氧化氮浓度 (0.38-0.87)
        X[:, 4] = np.random.uniform(0.38, 0.87, n_samples)
        
        # 特征6: RM - 平均房间数 (3.5-8.8)
        X[:, 5] = np.random.normal(6, 1, n_samples)
        X[:, 5] = np.clip(X[:, 5], 3.5, 8.8)
        
        # 特征7: AGE - 1940年前建造比例 (2-100)
        X[:, 6] = np.random.uniform(2, 100, n_samples)
        
        # 特征8: DIS - 到就业中心距离 (1-13)
        X[:, 7] = np.random.exponential(2, n_samples) + 1
        X[:, 7] = np.clip(X[:, 7], 1, 13)
        
        # 特征9: RAD - 公路可达性指数 (1-24)
        X[:, 8] = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 24], n_samples, 
                                   p=[0.3, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05])
        
        # 特征10: TAX - 物业税率 (187-711)
        X[:, 9] = np.random.uniform(187, 711, n_samples)
        
        # 特征11: PTRATIO - 师生比例 (12-22)
        X[:, 10] = np.random.uniform(12, 22, n_samples)
        
        # 特征12: B - 黑人比例 (0-397)
        X[:, 11] = np.random.uniform(0, 397, n_samples)
        
        # 特征13: LSTAT - 低地位人群比例 (1-38)
        X[:, 12] = np.random.exponential(7, n_samples)
        X[:, 12] = np.clip(X[:, 12], 1, 38)
        
        # 生成目标值（房价，单位：千美元）
        weights = np.array([
            -0.1,    # CRIM
            0.05,    # ZN
            -0.02,   # INDUS
            2.0,     # CHAS
            -2.0,    # NOX
            5.0,     # RM
            -0.01,   # AGE
            -0.5,    # DIS
            -0.1,    # RAD
            -0.005,  # TAX
            -0.5,    # PTRATIO
            0.005,   # B
            -0.5     # LSTAT
        ])
        
        y = X @ weights + np.random.normal(0, 3, n_samples)
        y = y.reshape(-1, 1)
        y = np.clip(y, 5, 50)  # 确保房价在合理范围（5-50千美元）
        
        # 划分训练集和测试集
        train_size = int(0.8 * n_samples)
        
        if train:
            self.X = X[:train_size]
            self.y = y[:train_size]
        else:
            self.X = X[train_size:]
            self.y = y[train_size:]
        
        # 关键修复：正确处理标准化器
        if train:
            # 如果是训练集，创建并拟合标准化器
            self.scaler_X = StandardScaler()
            self.scaler_y = StandardScaler()
            
          
            self.X = self.scaler_X.fit_transform(self.X)
            self.y = self.scaler_y.fit_transform(self.y)
            
        else:
            if scaler_X is None or scaler_y is None:
                 raise ValueError("测试集必须传入训练集的标准化器！")
            # 使用传入的标准化器
            self.scaler_X = scaler_X
            self.scaler_y = scaler_y
            self.X = self.scaler_X.transform(self.X)
            self.y = self.scaler_y.transform(self.y)
            
           
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = torch.FloatTensor(self.X[idx])
        y = torch.FloatTensor(self.y[idx])
        return x, y
    
    def get_scalers(self):
       """获取标准化器（只在训练集上有效）"""
       if hasattr(self, 'scaler_X') and hasattr(self, 'scaler_y'):
            return self.scaler_X, self.scaler_y
       else:
            raise RuntimeError("数据集没有标准化器属性")


def get_data_loaders(batch_size=32):
    """获取数据加载器（修复版本）"""
    # 关键：先创建训练集，获取标准化器
    train_dataset = BostonHousingDataset(train=True)
    scaler_X, scaler_y = train_dataset.get_scalers()
    
    # 使用训练集的标准化器创建测试集
    test_dataset = BostonHousingDataset(train=False, scaler_X=scaler_X, scaler_y=scaler_y)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, test_loader, scaler_X, scaler_y


if __name__ == "__main__":
    # 测试
    train_loader, test_loader, scaler_X, scaler_y = get_data_loaders(batch_size=16)
    
    print("修复后的波士顿房价数据集信息:")
    print(f"训练集大小: {len(train_loader.dataset)}")
    print(f"测试集大小: {len(test_loader.dataset)}")
    print(f"特征数量: {train_loader.dataset[0][0].shape[0]}")
    
    # 检查标准化是否正确
    train_features, train_targets = next(iter(train_loader))
    test_features, test_targets = next(iter(test_loader))
    
    print(f"\n标准化检查:")
    print(f"训练集特征均值: {train_features.mean():.4f} (应该接近0)")
    print(f"训练集特征标准差: {train_features.std():.4f} (应该接近1)")
    print(f"测试集特征均值: {test_features.mean():.4f} (不一定接近0)")
    print(f"测试集特征标准差: {test_features.std():.4f} (不一定接近1)")