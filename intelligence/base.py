"""
Base Intelligence Component
Shared interface for all ML components.

Author: Tanuj (placeholder for Aryan's integration)
Date: Jan 13, 2026
"""
from abc import ABC, abstractmethod
from typing import Dict, Any


class IntelligenceComponent(ABC):
    """
    Base class for all intelligence components.
    Ensures consistent interface across:
    - Categorizer
    - Anomaly Detector
    - Forecaster
    - Policy Learner
    """
    
    @abstractmethod
    def process(self, input_data: Dict) -> Dict:
        """
        Main processing method.
        
        Args:
            input_data: Dictionary with component-specific input
            
        Returns:
            Dictionary with 'result' and 'stats' keys
        """
        pass
    
    def validate_input(self, input_data: Dict, required_keys: list) -> bool:
        """Validate that required keys exist in input"""
        for key in required_keys:
            if key not in input_data:
                raise ValueError(f"Missing required key: {key}")
        return True
