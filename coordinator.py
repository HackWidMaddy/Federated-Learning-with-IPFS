from flask import Flask, request, jsonify
import torch
import os
import json
import gzip
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from datetime import datetime
from config import Config
from pinata_ipfs import get_pinata_client, PinataIPFS

app = Flask(__name__)

# Configuration
AGGREGATION_THRESHOLD = Config.AGGREGATION_THRESHOLD
TEMP_DIR = 'temp_models'
GLOBAL_MODEL_PATH = Config.GLOBAL_MODEL_PATH

# Storage
node_registry = {}  # node_id -> public_key_path
cid_queue = []  # List of (node_id, cid, timestamp) tuples
aggregation_history = []  # History of aggregations

# Initialize IPFS client (Pinata or local)
pinata_client = None
ipfs_local = None

# Initialize Pinata IPFS client (Pinata only)
try:
    api_key, api_secret, jwt = Config.get_pinata_credentials()
    pinata_client = get_pinata_client(api_key=api_key, api_secret=api_secret, jwt=jwt)
    print("Connected to Pinata IPFS")
    pinata_client.test_connection()
    print("[OK] Pinata IPFS client initialized")
except Exception as e:
    print(f"ERROR: Pinata initialization failed: {e}")
    print("  Please check your Pinata API credentials")
    pinata_client = None
    raise

ipfs_local = None  # Not used - Pinata only

# Create temp directory
os.makedirs(TEMP_DIR, exist_ok=True)


def verify_signature(node_id, payload, signature_hex):
    """Verify signature for a CID submission"""
    if node_id not in node_registry:
        print(f"Warning: Node {node_id} not in registry, skipping signature verification")
        return True  # Accept unknown nodes for now (register them first)
    
    try:
        pubkey_path = node_registry[node_id]
        with open(pubkey_path, 'rb') as f:
            pk = serialization.load_pem_public_key(f.read())
        
        # Reconstruct payload (without signature)
        payload_copy = {k: v for k, v in payload.items() if k != 'sig'}
        raw = json.dumps(payload_copy, sort_keys=True).encode()
        sig = bytes.fromhex(signature_hex)
        
        pk.verify(sig, raw)
        return True
    except Exception as e:
        print(f"Signature verification failed for node {node_id}: {e}")
        return False


def fetch_model_from_ipfs(cid, out_path):
    """Fetch model from Pinata IPFS only"""
    if not pinata_client:
        raise RuntimeError("Pinata client not initialized")
    
    try:
        print(f"  Fetching model from Pinata IPFS CID: {cid}...")
        print(f"  Gateway URL: https://gateway.pinata.cloud/ipfs/{cid}")
        
        # Download with retry logic
        max_retries = 3
        for attempt in range(max_retries):
            try:
                pinata_client.download_file(cid, out_path)
                
                # Verify file was downloaded
                if os.path.exists(out_path):
                    file_size = os.path.getsize(out_path)
                    if file_size > 0:
                        print(f"  [OK] Model downloaded: {out_path} ({file_size} bytes)")
                        return
                    else:
                        print(f"  [WARN] File downloaded but is empty (attempt {attempt+1}/{max_retries})")
                else:
                    print(f"  [WARN] File not found after download (attempt {attempt+1}/{max_retries})")
                
                # Wait before retry
                if attempt < max_retries - 1:
                    import time
                    time.sleep(2)  # Wait 2 seconds before retry
                    
            except Exception as e:
                print(f"  [WARN] Download attempt {attempt+1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    import time
                    time.sleep(2)
                else:
                    raise
        
        # If we get here, all retries failed
        raise RuntimeError(f"Failed to download {cid} after {max_retries} attempts")
        
    except Exception as e:
        print(f"  [ERROR] Pinata download failed for CID {cid}: {e}")
        import traceback
        traceback.print_exc()
        raise


def extract_state_dict(checkpoint):
    """
    Extract model state dict from checkpoint.
    Handles both direct state dicts and checkpoints with 'model_state_dict' key.
    """
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            return checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            return checkpoint['state_dict']
        else:
            # Assume entire dict is state dict
            return checkpoint
    else:
        return checkpoint


def load_checkpoint(path):
    """Load checkpoint, handling compressed files"""
    if path.endswith('.gz'):
        with gzip.open(path, 'rb') as f:
            return torch.load(f, map_location='cpu')
    else:
        return torch.load(path, map_location='cpu')


def average_models(model_paths):
    """
    Simple average aggregation of model state dicts.
    Handles transformers model checkpoints.
    """
    if not model_paths:
        raise ValueError("No model paths provided")
    
    print(f"Aggregating {len(model_paths)} models...")
    state_dicts = []
    
    for path in model_paths:
        try:
            checkpoint = load_checkpoint(path)
            state_dict = extract_state_dict(checkpoint)
            state_dicts.append(state_dict)
            print(f"  Loaded model: {path} ({len(state_dict)} layers)")
        except Exception as e:
            print(f"Error loading {path}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not state_dicts:
        raise ValueError("No valid models to aggregate")
    
    # Verify all state dicts have same keys
    base_keys = set(state_dicts[0].keys())
    for i, sd in enumerate(state_dicts[1:], 1):
        keys = set(sd.keys())
        if keys != base_keys:
            print(f"Warning: Model {i} has different keys. Missing: {base_keys - keys}, Extra: {keys - base_keys}")
            # Use intersection of all keys
            base_keys = base_keys.intersection(keys)
    
    # Average weights
    avg_state = {}
    print(f"  Averaging {len(base_keys)} layers...")
    
    for key in base_keys:
        tensors = [sd[key] for sd in state_dicts if key in sd]
        if not tensors:
            continue
        
        # Ensure all tensors have same shape
        shapes = [t.shape for t in tensors]
        if len(set(shapes)) > 1:
            print(f"Warning: Layer {key} has mismatched shapes: {shapes}")
            # Skip or use first shape
            continue
        
        # Average tensors
        stacked = torch.stack(tensors)
        avg_state[key] = stacked.mean(dim=0)
    
    print(f"[OK] Aggregation completed: {len(avg_state)} layers")
    return avg_state


def weighted_average_models(model_paths, weights=None):
    """Weighted average aggregation (weights can be based on dataset sizes)"""
    if not model_paths:
        raise ValueError("No model paths provided")
    
    if weights is None:
        weights = [1.0 / len(model_paths)] * len(model_paths)
    
    if len(weights) != len(model_paths):
        weights = [1.0 / len(model_paths)] * len(model_paths)
    
    print(f"Weighted aggregating {len(model_paths)} models...")
    state_dicts = []
    
    for path in model_paths:
        try:
            checkpoint = load_checkpoint(path)
            state_dict = extract_state_dict(checkpoint)
            state_dicts.append(state_dict)
        except Exception as e:
            print(f"Error loading {path}: {e}")
            continue
    
    if not state_dicts:
        raise ValueError("No valid models to aggregate")
    
    # Get common keys
    base_keys = set(state_dicts[0].keys())
    for sd in state_dicts[1:]:
        base_keys = base_keys.intersection(set(sd.keys()))
    
    # Weighted average
    avg_state = {}
    total_weight = sum(weights)
    
    for key in base_keys:
        tensors = [sd[key] for sd in state_dicts if key in sd]
        if not tensors:
            continue
        
        # Ensure same shape
        if len(set(t.shape for t in tensors)) > 1:
            continue
        
        weighted_sum = sum(
            weights[i] * state_dicts[i][key]
            for i in range(len(state_dicts))
            if key in state_dicts[i]
        )
        avg_state[key] = weighted_sum / total_weight
    
    print("Weighted aggregation completed")
    return avg_state


def clean_temp_files():
    """Clean up temporary model files"""
    if os.path.exists(TEMP_DIR):
        for filename in os.listdir(TEMP_DIR):
            file_path = os.path.join(TEMP_DIR, filename)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
            except Exception as e:
                print(f"Error deleting {file_path}: {e}")


def upload_to_ipfs(file_path, pin_name=None):
    """Upload file to Pinata IPFS only"""
    if not pinata_client:
        raise RuntimeError("Pinata client not initialized")
    
    try:
        cid = pinata_client.upload_file(file_path, pin_name=pin_name)
        return cid
    except Exception as e:
        error_msg = str(e)
        if "NO_SCOPES_FOUND" in error_msg or "403" in error_msg:
            print(f"[ERROR] Pinata upload failed: API key doesn't have required scopes")
            print(f"   Error: {error_msg}")
            print(f"   Solution: Go to https://app.pinata.cloud/ and ensure your API key has 'pinFileToIPFS' permission")
        else:
            print(f"[ERROR] Pinata upload failed: {e}")
        raise


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    ipfs_status = (pinata_client is not None) if Config.USE_PINATA else (ipfs_local is not None)
    return jsonify({
        'status': 'healthy',
        'ipfs_connected': ipfs_status,
        'ipfs_type': 'pinata' if Config.USE_PINATA else 'local',
        'queued_cids': len(cid_queue),
        'registered_nodes': len(node_registry)
    })


@app.route('/register_node', methods=['POST'])
def register_node():
    """Register a node's public key"""
    try:
        # Handle file upload (multipart/form-data)
        if 'file' in request.files:
            file = request.files['file']
            node_id = request.form.get('node_id')
            
            if not node_id:
                return jsonify({'error': 'node_id required'}), 400
            
            if file.filename == '':
                return jsonify({'error': 'No file provided'}), 400
            
            # Save public key file
            pubkey_path = f"{node_id}_pub.pem"
            file.save(pubkey_path)
            node_registry[node_id] = pubkey_path
            print(f"Registered node: {node_id} with key: {pubkey_path}")
            return jsonify({'status': 'registered', 'node_id': node_id, 'pubkey_path': pubkey_path})
        
        # Handle JSON payload (legacy support)
        elif request.is_json:
            data = request.get_json()
            node_id = data.get('node_id')
            pubkey_path = data.get('pubkey_path')
            
            if not node_id:
                return jsonify({'error': 'node_id required'}), 400
            
            if pubkey_path:
                if os.path.exists(pubkey_path):
                    node_registry[node_id] = pubkey_path
                    print(f"Registered node: {node_id} with key: {pubkey_path}")
                    return jsonify({'status': 'registered', 'node_id': node_id})
                else:
                    return jsonify({'error': f'Public key file not found: {pubkey_path}'}), 404
            else:
                return jsonify({'error': 'pubkey_path or file required'}), 400
        else:
            return jsonify({'error': 'File upload or JSON payload required'}), 400
    
    except Exception as e:
        print(f"Error in register_node: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/submit_cid', methods=['POST'])
def submit_cid():
    """Receive CID from a client node"""
    try:
        body = request.get_json()
        node_id = body.get('node_id')
        cid = body.get('cid')
        sig = body.get('sig')
        timestamp = body.get('ts', int(datetime.now().timestamp()))
        
        if not node_id or not cid:
            return jsonify({'error': 'node_id and cid required'}), 400
        
        # Verify signature
        if sig and not verify_signature(node_id, body, sig):
            return jsonify({'error': 'Invalid signature'}), 401
        
        # Add to queue
        cid_queue.append({
            'node_id': node_id,
            'cid': cid,
            'timestamp': timestamp
        })
        
        print(f"Received CID from {node_id}: {cid} (queue size: {len(cid_queue)})")
        
        return jsonify({
            'status': 'accepted',
            'node_id': node_id,
            'cid': cid,
            'queue_size': len(cid_queue)
        })
    
    except Exception as e:
        print(f"Error in submit_cid: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/aggregate', methods=['POST'])
def aggregate():
    """Aggregate models from queued CIDs"""
    ipfs_available = (pinata_client is not None) if Config.USE_PINATA else (ipfs_local is not None)
    
    if not ipfs_available:
        return jsonify({'error': 'IPFS not available'}), 503
    
    if len(cid_queue) < AGGREGATION_THRESHOLD:
        return jsonify({
            'error': f'Need at least {AGGREGATION_THRESHOLD} CIDs, got {len(cid_queue)}'
        }), 400
    
    try:
        # Clean temp directory
        clean_temp_files()
        
        # Fetch all models from IPFS
        model_paths = []
        used_cids = []
        download_errors = []
        
        print(f"\n{'='*60}")
        print(f"Fetching {len(cid_queue)} models from IPFS...")
        print(f"{'='*60}")
        
        for i, entry in enumerate(cid_queue):
            try:
                cid = entry['cid']
                node_id = entry.get('node_id', 'unknown')
                # Files from clients are compressed (.gz), so save with .gz extension
                out_path = os.path.join(TEMP_DIR, f'model_{i}_{node_id}.pth.gz')
                
                print(f"\n[{i+1}/{len(cid_queue)}] Fetching CID: {cid} (node: {node_id})")
                fetch_model_from_ipfs(cid, out_path)
                
                # Verify file was downloaded
                if not os.path.exists(out_path):
                    raise FileNotFoundError(f"Downloaded file not found: {out_path}")
                
                file_size = os.path.getsize(out_path)
                if file_size == 0:
                    raise ValueError(f"Downloaded file is empty: {out_path}")
                
                print(f"  [OK] Downloaded model {i+1}/{len(cid_queue)}: {cid} ({file_size} bytes)")
                
                model_paths.append(out_path)
                used_cids.append(cid)
            except Exception as e:
                error_msg = f"Failed to fetch CID {entry.get('cid', 'unknown')}: {str(e)}"
                print(f"  [ERROR] {error_msg}")
                download_errors.append(error_msg)
                import traceback
                traceback.print_exc()
                continue
        
        if not model_paths:
            error_response = {
                'error': 'Failed to fetch any models',
                'attempted_cids': len(cid_queue),
                'download_errors': download_errors[:5]  # First 5 errors
            }
            return jsonify(error_response), 500
        
        print(f"\n{'='*60}")
        print(f"Aggregating {len(model_paths)} models...")
        print(f"{'='*60}")
        
        # Aggregate models
        avg_state = average_models(model_paths)
        
        # Save global model (compressed for faster upload)
        checkpoint = {
            'model_state_dict': avg_state,
            'aggregated_from': len(model_paths),
            'timestamp': datetime.now().isoformat()
        }
        # Save compressed
        global_model_compressed = GLOBAL_MODEL_PATH + '.gz'
        with gzip.open(global_model_compressed, 'wb') as f:
            torch.save(checkpoint, f, _use_new_zipfile_serialization=False)
        print(f"\n[OK] Global model saved (compressed): {global_model_compressed}")
        
        # Upload compressed version
        upload_path = global_model_compressed
        
        # Upload global model to IPFS
        print(f"\n{'='*60}")
        print("Uploading global model to IPFS...")
        print(f"{'='*60}")
        global_cid = upload_to_ipfs(upload_path, pin_name=f"global_model_{int(datetime.now().timestamp())}")
        
        if Config.USE_PINATA:
            gateway_url = f"https://gateway.pinata.cloud/ipfs/{global_cid}"
            print(f"[OK] Global model uploaded: {global_cid}")
            print(f"  Gateway URL: {gateway_url}")
        else:
            print(f"[OK] Global model uploaded: {global_cid}")
        
        # Record aggregation
        aggregation_entry = {
            'timestamp': datetime.now().isoformat(),
            'global_cid': global_cid,
            'num_nodes': len(model_paths),
            'node_cids': used_cids
        }
        aggregation_history.append(aggregation_entry)
        
        # Clear queue
        cid_queue.clear()
        
        # Clean up temp files
        clean_temp_files()
        
        response_data = {
            'status': 'aggregated',
            'global_cid': global_cid,
            'num_models': len(model_paths),
            'aggregation_time': aggregation_entry['timestamp']
        }
        
        if Config.USE_PINATA:
            response_data['gateway_url'] = f"https://gateway.pinata.cloud/ipfs/{global_cid}"
        
        return jsonify(response_data)
    
    except Exception as e:
        print(f"Error in aggregate: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/get_global_model', methods=['GET'])
def get_global_model():
    """Get the latest global model CID"""
    if aggregation_history:
        latest = aggregation_history[-1]
        response = {
            'global_cid': latest['global_cid'],
            'timestamp': latest['timestamp'],
            'num_nodes': latest['num_nodes']
        }
        if Config.USE_PINATA:
            response['gateway_url'] = f"https://gateway.pinata.cloud/ipfs/{latest['global_cid']}"
        return jsonify(response)
    else:
        return jsonify({'error': 'No global model available yet'}), 404


@app.route('/status', methods=['GET'])
def status():
    """Get coordinator status"""
    return jsonify({
        'queued_cids': len(cid_queue),
        'cid_queue': cid_queue[-10:],  # Last 10 entries
        'registered_nodes': list(node_registry.keys()),
        'aggregation_count': len(aggregation_history),
        'latest_global_cid': aggregation_history[-1]['global_cid'] if aggregation_history else None,
        'ipfs_type': 'pinata' if Config.USE_PINATA else 'local'
    })


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Federated Learning Coordinator')
    parser.add_argument('--host', type=str, default=Config.COORDINATOR_HOST, help='Host to bind to')
    parser.add_argument('--port', type=int, default=Config.COORDINATOR_PORT, help='Port to bind to')
    parser.add_argument('--threshold', type=int, default=AGGREGATION_THRESHOLD,
                       help='Minimum nodes for aggregation')
    
    args = parser.parse_args()
    AGGREGATION_THRESHOLD = args.threshold
    
    print("=" * 60)
    print("Federated Learning Coordinator")
    print("=" * 60)
    print(f"Starting on {args.host}:{args.port}")
    print(f"IPFS: {'Pinata Cloud' if Config.USE_PINATA else 'Local'}")
    print(f"Aggregation threshold: {AGGREGATION_THRESHOLD}")
    print(f"Model: TinyLlama")
    print("=" * 60)
    
    app.run(host=args.host, port=args.port, debug=True)
