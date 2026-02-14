import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from data_loader import get_data_loaders
from model import LinearRegressionModel

class BostonHousingTester:
    """波士顿房价测试器"""
    def __init__(self, model_path):
        """
        初始化测试器
        Args:
            model_path: 模型文件路径
        """
        # 设置设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")
        
        # 加载模型
        self.checkpoint = torch.load(model_path, map_location=self.device)
        self.model_name = self.checkpoint.get('model_name', 'linear')
        
        # 创建模型
        self.model = self.create_model()
        self.model.load_state_dict(self.checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # 获取标准化器
        self.scaler_X = self.checkpoint['scaler_X']
        self.scaler_y = self.checkpoint['scaler_y']
        
        # 加载数据
        _, self.test_loader, _, _ = get_data_loaders(batch_size=32)
        
        print(f"加载模型: {model_path}")
        print(f"模型类型: {self.model_name}")
        print(f"测试集大小: {len(self.test_loader.dataset)}")
    
    def create_model(self):
        """创建模型"""
        if self.model_name == "linear":
            return LinearRegressionModel()
        elif self.model_name == "multi":
            return MultiLayerRegressionModel()
        else:
            raise ValueError(f"未知模型名称: {self.model_name}")
    
    def test(self):
        """测试模型"""
        print("\n" + "="*60)
        print("开始测试模型")
        print("="*60)
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for features, targets in self.test_loader:
                features = features.to(self.device)
                
                # 预测
                predictions = self.model(features)
                
                # 收集结果
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(targets.numpy())
        
        # 转换为numpy数组
        all_predictions = np.array(all_predictions).reshape(-1)
        all_targets = np.array(all_targets).reshape(-1)
        
        # 反标准化，得到原始尺度的预测值
        predictions_original = self.scaler_y.inverse_transform(all_predictions.reshape(-1, 1)).reshape(-1)
        targets_original = self.scaler_y.inverse_transform(all_targets.reshape(-1, 1)).reshape(-1)
        
        # 计算评估指标
        mse = mean_squared_error(targets_original, predictions_original)
        mae = mean_absolute_error(targets_original, predictions_original)
        rmse = np.sqrt(mse)
        r2 = r2_score(targets_original, predictions_original)
        
        # 打印结果
        print(f"\n评估指标（原始尺度）:")
        print(f"均方误差 (MSE): {mse:.4f}")
        print(f"均方根误差 (RMSE): {rmse:.4f}")
        print(f"平均绝对误差 (MAE): {mae:.4f}")
        print(f"决定系数 (R²): {r2:.4f}")
        
        # 绘制预测结果对比图
        self.plot_predictions(targets_original, predictions_original)
        
        # 绘制残差图
        self.plot_residuals(targets_original, predictions_original)
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'predictions': predictions_original,
            'targets': targets_original
        }
    
    def plot_predictions(self, targets, predictions):
        """绘制预测值与真实值对比图"""
        plt.figure(figsize=(10, 6))
        
        # 绘制散点图
        plt.scatter(targets, predictions, alpha=0.6, edgecolors='k', linewidth=0.5)
        
        # 绘制对角线（理想情况）
        min_val = min(min(targets), min(predictions))
        max_val = max(max(targets), max(predictions))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        plt.xlabel('Actual House Price ($1000s)')
        plt.ylabel('Predicted House Price ($1000s)')
        plt.title(f'Boston Housing Price Prediction ({self.model_name} model)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 添加R²值
        r2 = r2_score(targets, predictions)
        plt.text(0.05, 0.95, f'R² = {r2:.4f}', 
                transform=plt.gca().transAxes, fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(f'results/predictions_{self.model_name}.png', dpi=300, bbox_inches='tight')
        plt.show()
        print(f"预测结果图已保存到: results/predictions_{self.model_name}.png")
    
    def plot_residuals(self, targets, predictions):
        """绘制残差图"""
        residuals = targets - predictions
        
        plt.figure(figsize=(12, 5))
        
        # 子图1：残差分布
        plt.subplot(1, 2, 1)
        plt.hist(residuals, bins=20, edgecolor='black', alpha=0.7)
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title('Distribution of Residuals')
        plt.grid(True, alpha=0.3)
        
        # 子图2：残差 vs 预测值
        plt.subplot(1, 2, 2)
        plt.scatter(predictions, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
        plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residuals vs Predicted Values')
        plt.grid(True, alpha=0.3)
        
        plt.suptitle(f'Residual Analysis ({self.model_name} model)')
        plt.tight_layout()
        plt.savefig(f'results/residuals_{self.model_name}.png', dpi=300, bbox_inches='tight')
        plt.show()
        print(f"残差分析图已保存到: results/residuals_{self.model_name}.png")


def main():
    """主函数"""
    print("=" * 60)
    print("波士顿房价预测 - 测试脚本")
    print("=" * 60)
    
    # 选择要测试的模型
    model_path = "models/best_model_linear.pth"  # 可以改为其他模型路径
    
    # 创建测试器
    tester = BostonHousingTester(model_path)
    
    # 开始测试
    results = tester.test()
    
    # 打印一些样本的预测结果
    print(f"\n前10个样本的预测结果:")
    print(f"{'样本':<6} {'真实值':<10} {'预测值':<10} {'误差':<10}")
    print("-" * 40)
    for i in range(min(10, len(results['targets']))):
        actual = results['targets'][i]
        predicted = results['predictions'][i]
        error = actual - predicted
        print(f"{i+1:<6} {actual:<10.2f} {predicted:<10.2f} {error:<10.2f}")


if __name__ == "__main__":
    main()