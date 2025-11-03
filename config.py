"""
Configuration file for federated learning system.
Loads configuration from environment variables and .env file.
"""

import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Configuration class for the federated learning system"""
    
    # Lightweight model configuration (no LLM needed!)
    MODEL_INPUT_SIZE = int(os.getenv('MODEL_INPUT_SIZE', '100'))
    MODEL_HIDDEN_SIZE = int(os.getenv('MODEL_HIDDEN_SIZE', '64'))
    MODEL_OUTPUT_SIZE = int(os.getenv('MODEL_OUTPUT_SIZE', '10'))
    
    # Pinata IPFS configuration
    # MUST be set in .env file or environment variables
    PINATA_API_KEY = os.getenv('PINATA_API_KEY', '')
    PINATA_API_SECRET = os.getenv('PINATA_API_SECRET', '')
    PINATA_JWT = os.getenv('PINATA_JWT', '')
    
    # Use Pinata only (always enabled)
    USE_PINATA = True
    
    # Local IPFS fallback (if USE_PINATA is False)
    LOCAL_IPFS_API = '/ip4/127.0.0.1/tcp/5001'
    
    # Coordinator configuration
    COORDINATOR_HOST = os.getenv('COORDINATOR_HOST', '0.0.0.0')  # For server binding
    COORDINATOR_PORT = int(os.getenv('COORDINATOR_PORT', '8000'))
    # Client connects to localhost (127.0.0.1), not 0.0.0.0
    COORDINATOR_URL = os.getenv('COORDINATOR_URL', f"http://127.0.0.1:{COORDINATOR_PORT}")
    
    # Federated learning parameters (ULTRA optimized for speed)
    AGGREGATION_THRESHOLD = int(os.getenv('AGGREGATION_THRESHOLD', '2'))
    TRAIN_EPOCHS = float(os.getenv('TRAIN_EPOCHS', '0.1'))  # Ultra fast: 0.1 epoch (just a few steps!)
    LEARNING_RATE = float(os.getenv('LEARNING_RATE', '5e-5'))
    BATCH_SIZE = int(os.getenv('BATCH_SIZE', '16'))  # Larger batch = faster
    MAX_STEPS = int(os.getenv('MAX_STEPS', '3'))  # Fast: 3 steps with lightweight model
    FAST_MODE = os.getenv('FAST_MODE', 'True').lower() == 'true'  # Enable speed optimizations
    
    # Model paths
    MODEL_SAVE_PATH = 'model.pth'
    GLOBAL_MODEL_PATH = 'global_model.pth'
    
    @classmethod
    def get_pinata_credentials(cls):
        """Get Pinata credentials as tuple - prefer API key/secret over JWT (more permissions)"""
        # Prefer API key/secret if available (usually has more permissions)
        if cls.PINATA_API_KEY and cls.PINATA_API_SECRET:
            if cls.PINATA_API_KEY != 'your_pinata_api_key_here':
                return cls.PINATA_API_KEY, cls.PINATA_API_SECRET, None
        
        # Fall back to JWT if API key/secret not available
        if cls.PINATA_JWT:
            if cls.PINATA_JWT != 'your_jwt_token_here':
                return None, None, cls.PINATA_JWT
        
        raise ValueError(
            "No Pinata credentials found!\n"
            "Please set PINATA_API_KEY and PINATA_API_SECRET in .env file or environment variables.\n"
            "Copy .env.example to .env and add your Pinata credentials."
        )

