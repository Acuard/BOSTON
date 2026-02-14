import torch
import numpy as np
import pandas as pd

from model import LinearRegressionModel

class BostonHousingPredictor:
    """波士顿房价预测器"""
    def __init__(self, model_path):
        """
        初始化预测器
        Args:
            model_path: 模型文件路径
        """
        # 设置设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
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
        
        # 特征名称（根据波士顿房价数据集）
        self.feature_names = [
            'CRIM',     # 城镇人均犯罪率
            'ZN',       # 占地面积超过2.5万平方英尺的住宅用地比例
            'INDUS',    # 城镇非零售业务地区的比例
            'CHAS',     # 查尔斯河虚拟变量（如果河道边界则为1；否则为0）
            'NOX',      # 一氧化氮浓度（每千万分之一）
            'RM',       # 每处住房的平均房间数
            'AGE',      # 1940年之前建造的自住单位比例
            'DIS',      # 到波士顿五个就业中心的加权距离
            'RAD',      # 辐射状公路的可达性指数
            'TAX',      # 每10,000美元的全额物业税率
            'PTRATIO',  # 城镇师生比例
            'B',        # 1000(Bk - 0.63)^2，其中Bk是城镇黑人的比例
            'LSTAT'     # 人口中地位较低人群的百分数
        ]
        
        print(f"加载模型: {model_path}")
        print(f"模型类型: {self.model_name}")
    
    def create_model(self):
        """创建模型"""
        if self.model_name == "linear":
            return LinearRegressionModel()
        elif self.model_name == "multi":
            return MultiLayerRegressionModel()
        else:
            raise ValueError(f"未知模型名称: {self.model_name}")
    
    def predict(self, features):
        """
        预测房价
        Args:
            features: 特征值，可以是一个列表或numpy数组
        Returns:
            预测的房价（原始尺度）
        """
        # 转换为numpy数组
        if isinstance(features, list):
            features = np.array(features)
        
        # 确保形状正确
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # 标准化特征
        features_scaled = self.scaler_X.transform(features)
        
        # 转换为Tensor
        features_tensor = torch.FloatTensor(features_scaled).to(self.device)
        
        # 预测
        with torch.no_grad():
            prediction_scaled = self.model(features_tensor)
        
        # 反标准化，得到原始尺度的预测值
        prediction_original = self.scaler_y.inverse_transform(
            prediction_scaled.cpu().numpy()
        )
        
        return prediction_original[0][0]
    
    def predict_from_input(self):
        """从用户输入预测"""
        print("\n" + "="*60)
        print("波士顿房价预测 - 单样本预测")
        print("="*60)
        
        # 获取用户输入
        features = []
        print("\n请输入13个特征值：")
        for i, feature_name in enumerate(self.feature_names):
            # 提供默认值范围
            if i == 0:  # CRIM
                default_range = "0-100 (典型值: 0-10)"
            elif i == 5:  # RM
                default_range = "3-9 (典型值: 5-7)"
            elif i == 12:  # LSTAT
                default_range = "1-40 (典型值: 5-20)"
            else:
                default_range = "参考数据集范围"
            
            value = float(input(f"{i+1:2d}. {feature_name:<10} ({default_range}): "))
            features.append(value)
        
        # 预测
        try:
            prediction = self.predict(features)
            print(f"\n预测结果:")
            print(f"预测房价: ${prediction * 1000:.2f} (约{prediction:.2f}千美元)")
            
            # 显示特征重要性（仅适用于线性模型）
            if self.model_name == "linear":
                self.show_feature_importance(features)
                
        except Exception as e:
            print(f"预测出错: {e}")
    
    def show_feature_importance(self, features):
        """显示特征重要性（仅适用于线性模型）"""
        print(f"\n特征重要性分析:")
        print("-" * 40)
        
        # 获取模型权重
        weights = self.model.linear.weight.data.cpu().numpy()[0]
        
        # 创建DataFrame
        importance_df = pd.DataFrame({
            '特征': self.feature_names,
            '值': features,
            '权重': weights,
            '贡献': np.array(features) * weights
        })
        
        # 计算每个特征的贡献百分比
        total_contribution = sum(abs(importance_df['贡献']))
        importance_df['贡献百分比'] = abs(importance_df['贡献']) / total_contribution * 100
        
        # 排序并显示
        importance_df = importance_df.sort_values('贡献百分比', ascending=False)
        
        print(f"{'特征':<10} {'值':<10} {'权重':<10} {'贡献':<10} {'贡献%':<10}")
        print("-" * 60)
        for _, row in importance_df.iterrows():
            print(f"{row['特征']:<10} {row['值']:<10.4f} {row['权重']:<10.4f} "
                  f"{row['贡献']:<10.4f} {row['贡献百分比']:<10.2f}")
    
    def predict_sample(self):
        """预测一些样本数据"""
        print("\n预测示例样本:")
        print("-" * 40)
        
        # 示例样本（来自波士顿房价数据集）
        samples = [
            # 样本1：中等房价
            [0.02731, 0.0, 7.07, 0.0, 0.469, 6.421, 78.9, 4.9671, 2.0, 242.0, 17.8, 396.90, 9.14],
            # 样本2：较低房价
            [0.62739, 0.0, 8.14, 0.0, 0.538, 5.834, 56.5, 4.4986, 4.0, 307.0, 21.0, 395.62, 8.47],
            # 样本3：较高房价
            [0.04527, 0.0, 11.93, 0.0, 0.573, 6.120, 76.7, 2.2875, 1.0, 273.0, 21.0, 396.90, 9.08]
        ]
        
        sample_descriptions = [
            "中等房价样本",
            "较低房价样本", 
            "较高房价样本"
        ]
        
        for i, (sample, desc) in enumerate(zip(samples, sample_descriptions)):
            prediction = self.predict(sample)
            print(f"{desc}:")
            print(f"  特征: {sample[:3]}...")  # 只显示前3个特征
            print(f"  预测房价: ${prediction * 1000:.2f} (约{prediction:.2f}千美元)")
            print()


def main():
    """主函数"""
    print("=" * 60)
    print("波士顿房价预测 - 单样本预测脚本")
    print("=" * 60)
    
    # 选择模型
    model_path = "models/best_model_linear.pth"
    
    # 创建预测器
    predictor = BostonHousingPredictor(model_path)
    
    # 选择预测模式
    while True:
        print("\n选择预测模式:")
        print("1. 预测示例样本")
        print("2. 输入自定义特征")
        print("3. 退出")
        
        choice = input("请选择 (1-3): ").strip()
        
        if choice == "1":
            predictor.predict_sample()
        elif choice == "2":
            predictor.predict_from_input()
        elif choice == "3":
            print("退出程序。")
            break
        else:
            print("无效选择，请重新输入。")


if __name__ == "__main__":
    main()