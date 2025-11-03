# 🚀 Federated Learning with IPFS

A decentralized federated learning system that uses lightweight neural networks and Pinata Cloud IPFS for distributed model exchange. Fast, simple, and designed for easy experimentation.

## ✨ Features

- **Lightweight Model**: Ultra-fast training with a small neural network (~8K parameters)
- **Federated Learning**: Train models across multiple nodes without sharing raw data
- **IPFS Integration**: Use Pinata Cloud for distributed model storage and retrieval
- **Fast Training**: Complete training in <1 second per node
- **Easy Setup**: Simple Python implementation, no complex dependencies

## 🏗️ Architecture

```
┌─────────────┐      ┌─────────────┐
│  Node 1     │      │  Node 2     │
│  (Training) │      │  (Training) │
└──────┬──────┘      └──────┬──────┘
       │                    │
       │  Upload Models     │
       │  (IPFS/Pinata)     │
       │                    │
       └──────────┬─────────┘
                  │
          ┌───────▼────────┐
          │  Coordinator   │
          │  (Aggregation) │
          └───────┬────────┘
                  │
          ┌───────▼────────┐
          │  Global Model  │
          │  (IPFS/Pinata)  │
          └────────────────┘
```

## 📋 Requirements

- Python 3.8+
- Pinata Cloud account (free tier works)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Pinata Credentials

**Create `.env` file from example:**

```bash
cp .env.example .env
```

**Edit `.env` file and add your Pinata credentials:**

```bash
# .env
PINATA_API_KEY=your_pinata_api_key_here
PINATA_API_SECRET=your_pinata_api_secret_here
# Optional: Use JWT token instead
# PINATA_JWT=your_jwt_token_here
```

Get your credentials from [Pinata Cloud Dashboard](https://app.pinata.cloud/)

**Or set environment variables:**

```bash
# Windows PowerShell
$env:PINATA_API_KEY="your_api_key"
$env:PINATA_API_SECRET="your_api_secret"

# Linux/Mac
export PINATA_API_KEY=your_api_key
export PINATA_API_SECRET=your_api_secret
```

### 3. Start Coordinator

```bash
python coordinator.py
```

The coordinator will start on `http://localhost:8000`

### 4. Train and Submit Models (Node 1)

In a new terminal:

```bash
python client_node.py --node-id node1 --max-steps 3
```

### 5. Train and Submit Models (Node 2)

In another terminal:

```bash
python client_node.py --node-id node2 --max-steps 3
```

### 6. Aggregate Models

Once both nodes have submitted their models:

```bash
# Windows
curl.exe -X POST http://localhost:8000/aggregate

# Linux/Mac
curl -X POST http://localhost:8000/aggregate
```

## 📁 Project Structure

```
.
├── coordinator.py      # Central coordinator for model aggregation
├── client_node.py      # Client node for local training and upload
├── pinata_ipfs.py      # Pinata Cloud IPFS integration
├── config.py           # Configuration settings
├── app.py              # Streamlit web dashboard
├── requirements.txt     # Python dependencies
├── .env.example        # Environment variables template
└── README.md           # This file
```

## 🔧 Configuration

Key settings in `config.py`:

- `MODEL_INPUT_SIZE`: Input size for the neural network (default: 100)
- `MODEL_HIDDEN_SIZE`: Hidden layer size (default: 64)
- `MODEL_OUTPUT_SIZE`: Output size (default: 10)
- `MAX_STEPS`: Training steps per node (default: 3)
- `AGGREGATION_THRESHOLD`: Minimum nodes for aggregation (default: 2)

## 📖 Usage Examples

### Basic Training

```bash
# Train node with default settings
python client_node.py --node-id node1
```

### Custom Training Steps

```bash
# Train with 5 steps
python client_node.py --node-id node1 --max-steps 5
```

### Fetch Global Model

```bash
# Download and load latest global model before training
python client_node.py --node-id node1 --fetch-global
```

## 🎨 Web Dashboard (Streamlit UI)

A beautiful web interface to monitor and control the federated learning system:

```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`

**Features:**
- 📊 Real-time system overview
- 📦 Queue management and monitoring
- 🔄 One-click model aggregation
- 📈 Aggregation history
- 🔗 Direct links to IPFS models

## 🔍 API Endpoints

### Coordinator API

- `GET /health` - Health check
- `GET /status` - Coordinator status
- `POST /submit_cid` - Submit model CID
- `POST /aggregate` - Aggregate queued models
- `GET /get_global_model` - Get latest global model CID

### Example: Check Status

```bash
curl http://localhost:8000/status
```

## 🔐 Security Notes

- **API Keys**: Never commit API keys to version control. Use `.env` file (excluded by .gitignore)
- **Environment File**: Copy `.env.example` to `.env` and add your credentials
- **Private Keys**: Node keys (`*_key.pem`) are automatically generated and should not be shared
- **SSL**: SSL verification is disabled for testing. For production, use proper certificates
- **Credentials**: Never commit `.env` file - it's already in `.gitignore`

## 🐛 Troubleshooting

### Pinata Upload Fails

- Check API credentials in `config.py`
- Ensure API key has `pinFileToIPFS` permission
- Verify Pinata account is active

### Coordinator Connection Error

- Make sure coordinator is running: `python coordinator.py`
- Check URL in `config.py` (should be `http://127.0.0.1:8000`)

### SSL Certificate Error

- Windows SSL issues are handled automatically
- If problems persist, check firewall settings

## 📊 How It Works

1. **Local Training**: Each node trains a lightweight model on local (synthetic) data
2. **Model Upload**: Trained model is compressed and uploaded to Pinata IPFS
3. **CID Submission**: Node submits the IPFS CID (Content ID) to coordinator
4. **Aggregation**: Coordinator fetches all models, averages their weights
5. **Global Model**: Aggregated model is uploaded back to IPFS
6. **Distribution**: Nodes can fetch the global model for next round

## 🎯 Model Architecture

The system uses a simple 3-layer neural network:

```
Input (100) → Hidden (64) → Hidden (32) → Output (10)
```

Total: ~8,874 parameters (lightweight for fast training)

## 📝 License

MIT License - feel free to use for your projects!

## 🤝 Contributing

Contributions welcome! Open an issue or submit a PR.

## 📧 Support

For issues and questions, open a GitHub issue.

---

**Built with ❤️ for decentralized AI**
