"""
LSTM Savings Forecaster
Wrapper for your trained LSTM model.

Author: Tanuj
Date: Jan 13, 2026
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List

from intelligence.base import IntelligenceComponent


class LSTMSavingsForecaster(IntelligenceComponent):
    """
    Forecasts savings for 7-day, 30-day, 90-day horizons.
    """
    
    def __init__(self, model_path: str):
        """
        Args:
            model_path: Path to your trained LSTM (models/lstm_forecaster/model.pth)
        """
        print(f"[FORECASTER] Loading LSTM from {model_path}")
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Define model architecture (must match your training)
        self.model = self._build_model()
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        print("[FORECASTER] LSTM loaded successfully")
    
    def _build_model(self):
        """Reconstruct your LSTM architecture"""
        # Adjust this to match your exact model architecture
        class SavingsLSTM(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(1, 64, 2, batch_first=True)
                self.fc = nn.Linear(64, 1)
            
            def forward(self, x):
                lstm_out, _ = self.lstm(x)
                return self.fc(lstm_out[:, -1, :])
        
        return SavingsLSTM()
    
    def process(self, input_data: Dict) -> Dict:
        """
        Forecast savings.
        
        Input:
            {
                'historical_spending': [1000, 1200, 800, ...],  # Last 30 days
                'horizon': '7d' | '30d' | '90d',
                'current_balance': 50000
            }
        
        Output:
            {
                'result': {
                    'predicted_balance': [...],
                    'confidence_intervals': [...],
                    'method': 'lstm'
                },
                'stats': {...}
            }
        """
        historical = np.array(input_data['historical_spending']).reshape(-1, 1)
        horizon = input_data.get('horizon', '30d')
        
        forecast = self.forecast(historical, horizon)
        
        return {
            'result': forecast,
            'stats': {'method': 'lstm', 'horizon': horizon}
        }
    
    def forecast(self, historical: np.ndarray, horizon: str) -> Dict:
        """
        Generate forecast.
        """
        seq_len = len(historical)
        horizons = {'7d': 7, '30d': 30, '90d': 90}
        n_steps = horizons.get(horizon, 30)
        
        # Pad if less than 30 days of data
        if seq_len < 30:
            padding = np.zeros((30 - seq_len, 1))
            historical = np.vstack([padding, historical])
        
        # Prepare input sequence: shape should be (batch=1, seq_len=30, features=1)
        # historical is already (N, 1), just take last 30 and add batch dim
        input_seq = torch.FloatTensor(historical[-30:]).unsqueeze(0).to(self.device)
        # Shape: (1, 30, 1)
        
        predictions = []
        with torch.no_grad():
            for _ in range(n_steps):
                pred = self.model(input_seq)  # Last 30 days as input
                predictions.append(float(pred.item()))
                # Shift input: remove first, add prediction at end
                new_val = pred.view(1, 1, 1)  # Shape: (1, 1, 1)
                input_seq = torch.cat([input_seq[:, 1:, :], new_val], dim=1)
        
        return {
            'predicted_balance': predictions,
            'confidence_intervals': [[p * 0.9, p * 1.1] for p in predictions],  # Placeholder
            'method': 'lstm'
        }
