"""
Federated Learning Dashboard - Clean Simple UI
"""

import streamlit as st
import requests
import json
import os
import subprocess
import time
from datetime import datetime

# Page config
st.set_page_config(
    page_title="Federated Learning",
    page_icon="🤖",
    layout="wide"
)

COORDINATOR_URL = "http://localhost:8000"

# Clean CSS - White background, black text
st.markdown("""
<style>
    /* White background */
    .stApp {
        background-color: #ffffff;
    }
    
    /* All text black */
    h1, h2, h3, h4, h5, h6, p, label, span, div, li, td, th {
        color: #000000 !important;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main header */
    .main-header {
        background: #ffffff;
        border-bottom: 3px solid #1a73e8;
        padding: 1.5rem 0;
        margin-bottom: 2rem;
    }
    
    .main-header h1 {
        color: #000000 !important;
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    
    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 0.5rem 1.5rem;
        border-radius: 20px;
        font-weight: 600;
        margin-bottom: 2rem;
    }
    
    .status-online {
        background: #10b981;
        color: white !important;
    }
    
    .status-offline {
        background: #ef4444;
        color: white !important;
    }
    
    /* Section cards */
    .section-card {
        background: #ffffff;
        border: 2px solid #e5e7eb;
        border-radius: 12px;
        padding: 2rem;
        margin: 1.5rem 0;
    }
    
    .section-title {
        color: #000000 !important;
        font-size: 1.5rem;
        font-weight: 600;
        margin-bottom: 1.5rem;
        border-bottom: 2px solid #e5e7eb;
        padding-bottom: 0.5rem;
    }
    
    /* Node card */
    .node-card {
        background: #f9fafb;
        border: 2px solid #e5e7eb;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    
    /* Output box */
    .output-box {
        background: #f3f4f6;
        border: 1px solid #d1d5db;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
        max-height: 400px;
        overflow-y: auto;
    }
    
    /* Success result box */
    .result-box {
        background: #d1fae5;
        border: 2px solid #10b981;
        border-radius: 10px;
        padding: 2rem;
        margin: 1.5rem 0;
    }
    
    .result-box h3 {
        color: #065f46 !important;
        margin-top: 0;
    }
    
    .result-box code {
        background: white;
        padding: 0.5rem 1rem;
        border-radius: 6px;
        color: #065f46 !important;
        font-size: 1.1rem;
        display: block;
        margin: 1rem 0;
        word-break: break-all;
    }
    
    .result-box a {
        color: #059669 !important;
        font-weight: 600;
        font-size: 1.2rem;
        text-decoration: none;
    }
    
    /* Metrics */
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #000000 !important;
    }
    
    .metric-label {
        font-size: 1rem;
        color: #6b7280 !important;
        margin-top: 0.5rem;
    }
    
    /* Buttons */
    .stButton > button {
        background: #1a73e8;
        color: white !important;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        height: 3rem;
    }
    
    .stButton > button:hover {
        background: #1557b0;
    }
    
    /* Queue items */
    .queue-item {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=2)
def check_connection(url):
    try:
        response = requests.get(f"{url}/health", timeout=2)
        return response.status_code == 200
    except:
        return False


@st.cache_data(ttl=2)
def get_status(url):
    try:
        response = requests.get(f"{url}/status", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def train_node(node_id):
    """Train a single node and return output"""
    try:
        cmd = ["python", "client_node.py", "--node-id", str(node_id), "--max-steps", "3"]
        if os.name == 'nt':
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, 
                                     text=True, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        
        stdout, stderr = process.communicate(timeout=120)
        return process.returncode == 0, stdout, stderr
    except subprocess.TimeoutExpired:
        process.kill()
        return False, "", "Training timed out"
    except Exception as e:
        return False, "", str(e)


def aggregate(url):
    """Trigger aggregation"""
    try:
        response = requests.post(f"{url}/aggregate", timeout=120)
        return response.status_code == 200, response.json()
    except Exception as e:
        return False, {"error": str(e)}


def get_global_model(url):
    """Get latest global model"""
    try:
        response = requests.get(f"{url}/get_global_model", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🤖 Federated Learning Dashboard</h1>
    </div>
    """, unsafe_allow_html=True)
    
    # Connection check
    is_connected = check_connection(COORDINATOR_URL)
    
    if not is_connected:
        st.error("❌ Coordinator not running!")
        st.info("Start coordinator: `python coordinator.py`")
        if st.button("🔄 Retry"):
            st.cache_data.clear()
            st.rerun()
        return
    
    st.markdown('<div class="status-badge status-online">🟢 Coordinator Connected</div>', unsafe_allow_html=True)
    
    # Get status
    status = get_status(COORDINATOR_URL)
    queued = status.get('queued_cids', 0) if status else 0
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-value">{queued}</div><div class="metric-label">Queued Models</div>', unsafe_allow_html=True)
    with col2:
        ready = "Yes" if queued >= 2 else "No"
        st.markdown(f'<div class="metric-value">{ready}</div><div class="metric-label">Ready to Aggregate</div>', unsafe_allow_html=True)
    with col3:
        agg_count = status.get('aggregation_count', 0) if status else 0
        st.markdown(f'<div class="metric-value">{agg_count}</div><div class="metric-label">Total Aggregations</div>', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Train Models Section
    st.markdown("""
    <div class="section-card">
        <div class="section-title">🚀 Train Models</div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Node 1")
        if st.button("Train Node 1", key="train_node1", use_container_width=True):
            with st.spinner("Training Node 1..."):
                success, stdout, stderr = train_node("1")
                
                if success:
                    st.success("✅ Node 1 trained successfully!")
                    with st.expander("📋 View Output", expanded=False):
                        st.markdown(f'<div class="output-box">{stdout}</div>', unsafe_allow_html=True)
                    
                    # Extract CID from output
                    if "uploaded to Pinata IPFS:" in stdout:
                        lines = stdout.split('\n')
                        for line in lines:
                            if "uploaded to Pinata IPFS:" in line:
                                cid = line.split("uploaded to Pinata IPFS:")[-1].strip()
                                gateway_url = f"https://gateway.pinata.cloud/ipfs/{cid}"
                                st.info(f"**CID:** `{cid}`")
                                st.markdown(f"**URL:** [{gateway_url}]({gateway_url})")
                else:
                    st.error(f"❌ Node 1 failed: {stderr}")
                    with st.expander("📋 View Error", expanded=True):
                        st.markdown(f'<div class="output-box">{stderr}</div>', unsafe_allow_html=True)
                
                time.sleep(1)
                st.cache_data.clear()
                st.rerun()
    
    with col2:
        st.markdown("### Node 2")
        if st.button("Train Node 2", key="train_node2", use_container_width=True):
            with st.spinner("Training Node 2..."):
                success, stdout, stderr = train_node("2")
                
                if success:
                    st.success("✅ Node 2 trained successfully!")
                    with st.expander("📋 View Output", expanded=False):
                        st.markdown(f'<div class="output-box">{stdout}</div>', unsafe_allow_html=True)
                    
                    # Extract CID from output
                    if "uploaded to Pinata IPFS:" in stdout:
                        lines = stdout.split('\n')
                        for line in lines:
                            if "uploaded to Pinata IPFS:" in line:
                                cid = line.split("uploaded to Pinata IPFS:")[-1].strip()
                                gateway_url = f"https://gateway.pinata.cloud/ipfs/{cid}"
                                st.info(f"**CID:** `{cid}`")
                                st.markdown(f"**URL:** [{gateway_url}]({gateway_url})")
                else:
                    st.error(f"❌ Node 2 failed: {stderr}")
                    with st.expander("📋 View Error", expanded=True):
                        st.markdown(f'<div class="output-box">{stderr}</div>', unsafe_allow_html=True)
                
                time.sleep(1)
                st.cache_data.clear()
                st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Aggregate Section
    st.markdown("""
    <div class="section-card">
        <div class="section-title">🔄 Aggregate Models</div>
    </div>
    """, unsafe_allow_html=True)
    
    if queued >= 2:
        st.success(f"✅ {queued} models ready for aggregation!")
        
        if st.button("🔄 Aggregate & Get Final URL", type="primary", use_container_width=True):
            with st.spinner("Aggregating models... This may take 1-2 minutes."):
                success, result = aggregate(COORDINATOR_URL)
                
                if success:
                    st.balloons()
                    global_cid = result.get('global_cid', '')
                    gateway_url = result.get('gateway_url', '')
                    
                    st.markdown(f"""
                    <div class="result-box">
                        <h3>🎉 Final Model Ready!</h3>
                        <p><strong>Pinata Gateway URL:</strong></p>
                        <code>{gateway_url}</code>
                        <p><a href="{gateway_url}" target="_blank">🔗 Open in Browser</a></p>
                        <p><strong>CID:</strong> <code>{global_cid}</code></p>
                        <p><strong>Models Aggregated:</strong> {result.get('num_models', 0)}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Copy button
                    st.code(gateway_url, language=None)
                else:
                    st.error(f"❌ Aggregation failed: {result.get('error', 'Unknown error')}")
                    if 'download_errors' in result:
                        st.error("**Download Errors:**")
                        for error in result['download_errors']:
                            st.error(f"  • {error}")
                
                time.sleep(2)
                st.cache_data.clear()
                st.rerun()
    else:
        st.info(f"⏳ Need 2 models. Currently: {queued} model(s) in queue")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Current Queue
    if status:
        cid_queue = status.get('cid_queue', [])
        if cid_queue:
            st.markdown("### 📦 Models in Queue")
            for entry in cid_queue:
                cid = entry.get('cid', '')
                node_id = entry.get('node_id', 'unknown')
                gateway_url = f"https://gateway.pinata.cloud/ipfs/{cid}"
                st.markdown(f"""
                <div class="queue-item">
                    <strong>Node {node_id}</strong><br>
                    <code>{cid}</code><br>
                    <a href="{gateway_url}" target="_blank">🔗 View on IPFS</a>
                </div>
                """, unsafe_allow_html=True)
        
        # Latest Global Model
        global_model = get_global_model(COORDINATOR_URL)
        if global_model:
            st.markdown("### 🌐 Latest Global Model")
            gateway_url = global_model.get('gateway_url', '')
            if gateway_url:
                st.markdown(f"""
                <div class="result-box">
                    <p><strong>URL:</strong> <a href="{gateway_url}" target="_blank">{gateway_url}</a></p>
                    <p><strong>CID:</strong> <code>{global_model.get('global_cid', 'N/A')}</code></p>
                </div>
                """, unsafe_allow_html=True)
    
    # Refresh
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔄 Refresh Status"):
        st.cache_data.clear()
        st.rerun()


if __name__ == "__main__":
    main()
