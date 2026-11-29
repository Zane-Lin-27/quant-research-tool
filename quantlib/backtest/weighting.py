"""
高性能收益率驱动的多资产组合回测框架 - 权重管理模块

支持多种组合权重方案:
- 等权 (EqualWeight)
- 波动率倒数 (InverseVolatility)
- 风险平价 (RiskParity)
- 最小方差 (MinimumVariance)
- 动量加权 (MomentumWeight)
- 自定义权重函数
"""

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd


class WeightingScheme:
    """
    组合权重管理器
    
    所有方法均基于收益率矩阵计算, 不依赖价格或市值
    
    输入:
        returns_matrix: pd.DataFrame, index=date, columns=assets, values=returns
    """
    
    @staticmethod
    def equal_weight(assets: List[str]) -> Dict[str, float]:
        """等权重"""
        n = len(assets)
        if n == 0:
            return {}
        w = 1.0 / n
        return {a: w for a in assets}
    
    @staticmethod
    def inverse_volatility(returns_matrix: pd.DataFrame,
                           lookback: int = 60,
                           min_periods: int = 20) -> Dict[str, float]:
        """
        波动率倒数加权
        波动率越低的资产获得越高权重
        """
        if len(returns_matrix) == 0:
            return {}
        
        tail = returns_matrix.iloc[-lookback:]
        vols = tail.std()
        vols = vols.replace(0, np.nan).dropna()
        
        if len(vols) == 0:
            return WeightingScheme.equal_weight(returns_matrix.columns.tolist())
        
        inv_vols = 1.0 / vols
        weights = inv_vols / inv_vols.sum()
        return weights.to_dict()
    
    @staticmethod
    def risk_parity(returns_matrix: pd.DataFrame,
                    lookback: int = 60,
                    max_iter: int = 1000,
                    tol: float = 1e-8) -> Dict[str, float]:
        """
        风险平价加权 (每个资产对组合风险的贡献相等)
        使用迭代算法求解
        """
        if len(returns_matrix) == 0:
            return {}
        
        tail = returns_matrix.iloc[-lookback:]
        cov = tail.cov().values
        n = cov.shape[0]
        assets = returns_matrix.columns.tolist()
        
        # 初始化等权
        w = np.ones(n) / n
        
        for _ in range(max_iter):
            sigma_p = np.sqrt(w @ cov @ w)
            if sigma_p < 1e-12:
                break
            
            # 边际风险贡献
            mrc = cov @ w / sigma_p
            # 风险贡献
            rc = w * mrc
            # 目标: 每个资产的风险贡献相等
            target_rc = sigma_p / n
            
            # 更新权重 (避免除以0或负值)
            rc_safe = np.maximum(rc, 1e-12)
            w_new = w * (target_rc / rc_safe)
            w_new = np.maximum(w_new, 0)  # 确保非负
            w_sum = w_new.sum()
            if w_sum < 1e-12:
                w_new = np.ones(n) / n
            else:
                w_new = w_new / w_sum
            
            if np.max(np.abs(w_new - w)) < tol:
                w = w_new
                break
            w = w_new
        
        # 确保权重归一化且非负
        w = np.maximum(w, 0)
        w = w / w.sum()
        return {assets[i]: w[i] for i in range(n)}
    
    @staticmethod
    def minimum_variance(returns_matrix: pd.DataFrame,
                         lookback: int = 60,
                         allow_short: bool = False) -> Dict[str, float]:
        """
        最小方差组合
        如果不允许做空, 使用简化的迭代投影算法
        """
        if len(returns_matrix) == 0:
            return {}
        
        tail = returns_matrix.iloc[-lookback:]
        cov = tail.cov().values
        n = cov.shape[0]
        assets = returns_matrix.columns.tolist()
        
        try:
            inv_cov = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            # 奇异矩阵, 退化为等权
            return WeightingScheme.equal_weight(assets)
        
        ones = np.ones(n)
        w = inv_cov @ ones / (ones @ inv_cov @ ones)
        
        if not allow_short:
            w = np.maximum(w, 0)
            w_sum = w.sum()
            if w_sum > 0:
                w = w / w_sum
            else:
                w = np.ones(n) / n
        
        return {assets[i]: w[i] for i in range(n)}
    
    @staticmethod
    def momentum_weight(returns_matrix: pd.DataFrame,
                        lookback: int = 20,
                        vol_adjust: bool = True) -> Dict[str, float]:
        """
        动量加权: 过去 lookback 日累计收益率高的资产获得更大权重
        vol_adjust: 是否使用波动率调整后的动量
        """
        if len(returns_matrix) == 0:
            return {}
        
        tail = returns_matrix.iloc[-lookback:]
        assets = returns_matrix.columns.tolist()
        
        cum_rets = tail.apply(lambda x: np.prod(1 + x) - 1)
        
        if vol_adjust:
            vols = tail.std()
            vols = vols.replace(0, np.nan).fillna(vols.mean())
            scores = cum_rets / vols
        else:
            scores = cum_rets
        
        # 使用 softmax 转换为权重
        scores_centered = scores - scores.mean()
        exp_scores = np.exp(scores_centered)
        weights = exp_scores / exp_scores.sum()
        
        return weights.to_dict()
    
    @staticmethod
    def max_diversification(returns_matrix: pd.DataFrame,
                            lookback: int = 60) -> Dict[str, float]:
        """
        最大分散化组合
        最大化分散化比率 = 加权平均波动率 / 组合波动率
        """
        if len(returns_matrix) == 0:
            return {}
        
        tail = returns_matrix.iloc[-lookback:]
        cov = tail.cov().values
        vols = tail.std().values
        n = cov.shape[0]
        assets = returns_matrix.columns.tolist()
        
        try:
            inv_cov = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            return WeightingScheme.equal_weight(assets)
        
        w = inv_cov @ vols
        w = np.maximum(w, 0)
        w_sum = w.sum()
        if w_sum > 0:
            w = w / w_sum
        else:
            w = np.ones(n) / n
        
        return {assets[i]: w[i] for i in range(n)}
    
    @staticmethod
    def custom_weight(assets: List[str], 
                      weight_func: Callable,
                      returns_matrix: Optional[pd.DataFrame] = None,
                      **kwargs) -> Dict[str, float]:
        """
        自定义权重函数接口
        
        Args:
            assets: 资产列表
            weight_func: 自定义函数, 签名为 f(assets, returns_matrix, **kwargs) -> Dict[str, float]
            returns_matrix: 收益率矩阵
        """
        return weight_func(assets, returns_matrix, **kwargs)
