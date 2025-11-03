import torch
import torch.nn as nn
import torch.optim as optim
import requests
import json
import time
import os
import gzip
import numpy as np
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from config import Config
from pinata_ipfs import get_pinata_client, PinataIPFS


# Load or create keypair for signing
def load_or_create_keys(path_private='node_key.pem', path_public='node_pub.pem'):
    try:
        with open(path_private, 'rb') as f:
            sk = serialization.load_pem_private_key(f.read(), password=None)
        print(f"Loaded existing keys from {path_private}")
    except FileNotFoundError:
        print("Generating new keypair...")
        sk = ed25519.Ed25519PrivateKey.generate()
        pk = sk.public_key()
        with open(path_private, 'wb') as f:
            f.write(sk.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption()
            ))
        with open(path_public, 'wb') as f:
            f.write(pk.public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo
            ))
        print(f"Generated new keys: {path_private}, {path_public}")
    return sk


# Simple lightweight neural network - SUPER FAST!
class SimpleNet(nn.Module):
    """Ultra-lightweight neural network for federated learning"""
    def __init__(self, input_size=100, hidden_size=64, output_size=10):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


def load_model(input_size=100, hidden_size=64, output_size=10):
    """Load lightweight neural network - INSTANT!"""
    print(f"Creating lightweight model (input={input_size}, hidden={hidden_size}, output={output_size})...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleNet(input_size, hidden_size, output_size).to(device)
    
    param_count = sum(p.numel() for p in model.parameters())
    print(f"✓ Model created: {param_count:,} parameters (~{param_count/1e6:.2f}M)")
    print(f"  Device: {device}")
    
    return model, None  # No tokenizer needed for simple ML model


def save_model(model, tokenizer, path='model.pth', compress=True):
    """Save model state dict with optional compression"""
    print(f"Saving model to {path}...")
    
    # Save model state dict (super simple!)
    checkpoint = {
        'model_state_dict': model.state_dict(),
    }
    
    if compress:
        # Save compressed version
        compressed_path = path + '.gz'
        with gzip.open(compressed_path, 'wb') as f:
            torch.save(checkpoint, f, _use_new_zipfile_serialization=False)
        print(f"✓ Model saved (compressed): {compressed_path}")
        return compressed_path, None
    else:
        torch.save(checkpoint, path)
        print(f"✓ Model saved: {path}")
        return path, None


def load_model_from_file(model, tokenizer, model_path='model.pth'):
    """Load model state dict from file (handles compressed files)"""
    print(f"Loading model from {model_path}...")
    
    if model_path.endswith('.gz'):
        # Decompress and load
        with gzip.open(model_path, 'rb') as f:
            checkpoint = torch.load(f, map_location='cpu')
    else:
        checkpoint = torch.load(model_path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"✓ Model loaded from {model_path}")
    return model


def upload_to_ipfs(path='model.pth', pinata_client=None):
    """Upload model to IPFS using Pinata only"""
    if pinata_client is None:
        api_key, api_secret, jwt = Config.get_pinata_credentials()
        pinata_client = get_pinata_client(api_key=api_key, api_secret=api_secret, jwt=jwt)
    
    print(f"Uploading {path} to Pinata IPFS...")
    try:
        cid = pinata_client.upload_file(path, pin_name=f"fl_model_{int(time.time())}")
        return cid
    except Exception as e:
        error_msg = str(e)
        if "NO_SCOPES_FOUND" in error_msg or "403" in error_msg:
            print(f"❌ Pinata upload failed: API key doesn't have required scopes")
            print(f"   Error: {error_msg}")
            print(f"   Solution: Go to https://app.pinata.cloud/ and ensure your API key has 'pinFileToIPFS' permission")
            print(f"   Or use API Key/Secret instead of JWT if you have them")
        else:
            print(f"❌ Pinata upload failed: {e}")
        raise


def fetch_global_model(cid, output_path='global_model.pth', pinata_client=None):
    """Fetch global model from Pinata IPFS"""
    if pinata_client is None:
        api_key, api_secret, jwt = Config.get_pinata_credentials()
        pinata_client = get_pinata_client(api_key=api_key, api_secret=api_secret, jwt=jwt)
    
    print(f"Fetching global model from Pinata IPFS CID: {cid}...")
    try:
        pinata_client.download_file(cid, output_path)
        return output_path
    except Exception as e:
        print(f"❌ Pinata download failed: {e}")
        raise


def post_cid_to_coordinator(cid, node_id='node1', coordinator_url=None, sk=None):
    """Send CID to coordinator"""
    if coordinator_url is None:
        coordinator_url = f"{Config.COORDINATOR_URL}/submit_cid"
    
    payload = {'node_id': node_id, 'cid': cid, 'ts': int(time.time())}
    raw = json.dumps(payload, sort_keys=True).encode()
    signature = sk.sign(raw).hex()
    payload['sig'] = signature
    
    try:
        response = requests.post(coordinator_url, json=payload, timeout=30)
        response.raise_for_status()
        print(f"✓ CID submitted to coordinator: {response.json()}")
        return response.json()
    except Exception as e:
        print(f"Error submitting CID to coordinator: {e}")
        raise


def get_latest_global_cid(coordinator_url=None):
    """Get latest global model CID from coordinator"""
    if coordinator_url is None:
        coordinator_url = Config.COORDINATOR_URL
    
    try:
        response = requests.get(f"{coordinator_url}/get_global_model", timeout=10)
        response.raise_for_status()
        data = response.json()
        return data.get('global_cid')
    except Exception as e:
        print(f"Error getting global model CID: {e}")
        return None


def prepare_training_data(num_samples=10, input_size=100, output_size=10):
    """
    Prepare simple training data - just random data for testing!
    Super fast - no tokenization needed.
    """
    # Generate synthetic data - INSTANT!
    X = torch.randn(num_samples, input_size)
    y = torch.randint(0, output_size, (num_samples,))
    
    return X, y


def train_local_model(model, tokenizer=None, epochs=1, learning_rate=0.01, batch_size=8, fast_mode=True, max_steps=3):
    """
    ULTRA-FAST training with lightweight model - ACTUAL training, but instant!
    """
    print(f"🚀 Training lightweight model: {max_steps} steps...")
    
    device = next(model.parameters()).device
    model.train()
    
    # Prepare simple data
    X, y = prepare_training_data(num_samples=20, input_size=100, output_size=10)
    X, y = X.to(device), y.to(device)
    
    # Setup optimizer and loss
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    print(f"  Training on {len(X)} samples...", flush=True)
    
    # Simple training loop - FAST!
    for step in range(1, max_steps + 1):
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(X)
        loss = criterion(outputs, y)
        
        # Backward pass (FAST with small model!)
        loss.backward()
        optimizer.step()
        
        print(f"  ✓ Step {step}/{max_steps}, Loss: {loss.item():.4f}", flush=True)
    
    print(f"✓ Training completed in <1 second!")
    return model


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Federated Learning Client Node - Lightweight ML Model')
    parser.add_argument('--node-id', type=str, default='node1', help='Unique node identifier')
    parser.add_argument('--coordinator-url', type=str, default=None,
                       help='Coordinator base URL (default: from config)')
    parser.add_argument('--train-epochs', type=float, default=None,
                       help=f'Number of training epochs (default: {Config.TRAIN_EPOCHS}, can be < 1)')
    parser.add_argument('--max-steps', type=int, default=None,
                       help=f'Maximum training steps (default: {Config.MAX_STEPS}, overrides epochs)')
    parser.add_argument('--learning-rate', type=float, default=None,
                       help=f'Learning rate (default: {Config.LEARNING_RATE})')
    parser.add_argument('--batch-size', type=int, default=None,
                       help=f'Batch size (default: {Config.BATCH_SIZE})')
    parser.add_argument('--fast-mode', action='store_true', default=Config.FAST_MODE,
                       help='Enable ultra-speed optimizations (default: True)')
    parser.add_argument('--no-fast-mode', dest='fast_mode', action='store_false',
                       help='Disable speed optimizations')
    parser.add_argument('--fetch-global', action='store_true',
                       help='Fetch and load global model before training')
    parser.add_argument('--model-path', type=str, default=Config.MODEL_SAVE_PATH,
                       help='Local model file path')
    
    args = parser.parse_args()
    
    # Use config defaults if not provided
    epochs = args.train_epochs if args.train_epochs is not None else Config.TRAIN_EPOCHS
    max_steps = args.max_steps if args.max_steps is not None else Config.MAX_STEPS
    lr = args.learning_rate if args.learning_rate is not None else Config.LEARNING_RATE
    batch_size = args.batch_size if args.batch_size is not None else Config.BATCH_SIZE
    fast_mode = args.fast_mode
    
    coordinator_url = args.coordinator_url or Config.COORDINATOR_URL
    
    print("=" * 60)
    print(f"Federated Learning Client Node: {args.node_id}")
    print("=" * 60)
    
    # Load or create keys
    sk = load_or_create_keys(
        path_private=f'{args.node_id}_key.pem',
        path_public=f'{args.node_id}_pub.pem'
    )
    
    # Initialize Pinata client (always use Pinata)
    api_key, api_secret, jwt = Config.get_pinata_credentials()
    pinata_client = get_pinata_client(api_key=api_key, api_secret=api_secret, jwt=jwt)
    print("Testing Pinata connection...")
    pinata_client.test_connection()
    
    # Load lightweight model
    model, tokenizer = load_model()
    
    # Optionally fetch and load global model
    if args.fetch_global:
        print("\nFetching latest global model...")
        global_cid = get_latest_global_cid(coordinator_url)
        if global_cid:
            fetch_global_model(global_cid, Config.GLOBAL_MODEL_PATH, pinata_client)
            if os.path.exists(Config.GLOBAL_MODEL_PATH):
                # Need to create model first before loading
                model = load_model()
                load_model_from_file(model, tokenizer, Config.GLOBAL_MODEL_PATH)
        else:
            print("  No global model available yet, starting from base model")
    
    # Train on local data (ULTRA FAST!)
    print(f"\n{'='*60}")
    print(f"⚡ ULTRA-FAST MODE: max {max_steps} steps")
    print(f"{'='*60}")
    train_local_model(model, tokenizer, epochs=epochs, learning_rate=lr, batch_size=batch_size, 
                     fast_mode=fast_mode, max_steps=max_steps)
    
    # Save model (compressed for faster upload)
    print(f"\n{'='*60}")
    model_path, _ = save_model(model, tokenizer, args.model_path, compress=True)
    
    # Upload to IPFS (use compressed path if compression was enabled)
    upload_path = model_path  # May be .pth.gz if compressed
    print(f"\n{'='*60}")
    cid = upload_to_ipfs(upload_path, pinata_client)
    
    # Send CID to coordinator
    post_cid_to_coordinator(
        cid,
        node_id=args.node_id,
        coordinator_url=f'{coordinator_url}/submit_cid',
        sk=sk
    )
    
    print(f"\n{'='*60}")
    print(f"✓ Client node {args.node_id} completed:")
    print(f"  - Trained lightweight model")
    print(f"  - Uploaded to IPFS: {cid}")
    print(f"  - Submitted to coordinator")
    if Config.USE_PINATA:
        print(f"  - Pinata Gateway: https://gateway.pinata.cloud/ipfs/{cid}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
