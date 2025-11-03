"""
Pinata Cloud IPFS integration module.
Provides upload and download functions for IPFS via Pinata API.
"""

import requests
import os
from typing import Optional
import urllib3

# Disable SSL warnings for Windows compatibility (testing only)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class PinataIPFS:
    """Client for Pinata Cloud IPFS API"""
    
    def __init__(self, api_key: str, api_secret: str, jwt: Optional[str] = None):
        """
        Initialize Pinata IPFS client.
        
        Args:
            api_key: Pinata API Key
            api_secret: Pinata API Secret
            jwt: Optional JWT token (alternative to API key/secret)
        """
        self.api_key = api_key
        self.api_secret = api_secret
        self.jwt = jwt
        
        # Pinata API endpoints
        self.pinata_gateway = "https://gateway.pinata.cloud"
        self.pinata_api = "https://api.pinata.cloud"
        
        # Determine auth method
        # When using JWT, we use Bearer token (no Content-Type header needed - requests handles multipart)
        # When using API key/secret, we set headers but don't override Content-Type for multipart
        if jwt:
            self.headers = {
                "Authorization": f"Bearer {jwt}"
            }
        else:
            self.headers = {
                "pinata_api_key": api_key,
                "pinata_secret_api_key": api_secret
            }
        self.auth_type = 'jwt' if jwt else 'api_key'
    
    def upload_file(self, file_path: str, pin_name: Optional[str] = None) -> str:
        """
        Upload a file to Pinata IPFS.
        
        Args:
            file_path: Path to file to upload
            pin_name: Optional name for the pin
            
        Returns:
            IPFS CID (Content Identifier)
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        url = f"{self.pinata_api}/pinning/pinFileToIPFS"
        
        # Read file completely
        with open(file_path, 'rb') as f:
            file_data = f.read()
        
        # Prepare multipart form data
        files = {
            'file': (os.path.basename(file_path), file_data)
        }
        
        # Prepare metadata - Pinata expects JSON string in pinataMetadata
        data = {}
        if pin_name:
            import json
            data['pinataMetadata'] = json.dumps({'name': pin_name})
        
        # For multipart/form-data, requests will set Content-Type automatically
        # Don't override it! Just use the auth headers
        headers = self.headers.copy()
        
        try:
            response = requests.post(
                url,
                files=files,
                headers=headers,  # Don't set Content-Type - requests handles it for multipart
                data=data,
                timeout=300  # 5 minutes timeout for large files
            )
            
            # Print response for debugging if error
            if response.status_code != 200:
                print(f"Pinata API Error Response: {response.text}")
            
            response.raise_for_status()
            result = response.json()
            
            # Try both possible response formats
            cid = result.get('IpfsHash') or result.get('cid') or result.get('hash')
            
            if not cid:
                raise ValueError(f"Upload failed - no CID in response: {response.text}")
            
            print(f"✓ File uploaded to Pinata IPFS: {cid}")
            print(f"  Gateway URL: {self.pinata_gateway}/ipfs/{cid}")
            return cid
        
        except requests.exceptions.RequestException as e:
            print(f"Error uploading to Pinata: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"Response status: {e.response.status_code}")
                print(f"Response text: {e.response.text}")
            raise
    
    def upload_bytes(self, data: bytes, filename: str = "model.pth") -> str:
        """
        Upload bytes data to Pinata IPFS.
        
        Args:
            data: Bytes data to upload
            filename: Filename for the upload
            
        Returns:
            IPFS CID
        """
        import io
        
        url = f"{self.pinata_api}/pinning/pinFileToIPFS"
        
        files = {'file': (filename, io.BytesIO(data))}
        
        try:
            response = requests.post(
                url,
                files=files,
                headers=self.headers,
                timeout=300
            )
            response.raise_for_status()
            result = response.json()
            cid = result.get('IpfsHash')
            
            if not cid:
                raise ValueError(f"Upload failed: {response.text}")
            
            print(f"✓ Data uploaded to Pinata IPFS: {cid}")
            return cid
        
        except requests.exceptions.RequestException as e:
            print(f"Error uploading to Pinata: {e}")
            if hasattr(e.response, 'text'):
                print(f"Response: {e.response.text}")
            raise
    
    def download_file(self, cid: str, output_path: str) -> str:
        """
        Download a file from Pinata IPFS by CID.
        
        Args:
            cid: IPFS Content Identifier
            output_path: Path to save the downloaded file
            
        Returns:
            Path to downloaded file
        """
        url = f"{self.pinata_gateway}/ipfs/{cid}"
        
        try:
            # Disable SSL verification for Windows compatibility (testing only)
            # For production, install proper certificates or use API endpoint
            response = requests.get(url, timeout=300, stream=True, verify=False)
            response.raise_for_status()
            
            # Create directory if needed
            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
            
            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            print(f"✓ File downloaded from Pinata IPFS: {cid}")
            print(f"  Saved to: {output_path}")
            return output_path
        
        except requests.exceptions.RequestException as e:
            print(f"Error downloading from Pinata: {e}")
            raise
    
    def download_bytes(self, cid: str) -> bytes:
        """
        Download data from Pinata IPFS as bytes.
        
        Args:
            cid: IPFS Content Identifier
            
        Returns:
            File contents as bytes
        """
        url = f"{self.pinata_gateway}/ipfs/{cid}"
        
        try:
            # Disable SSL verification for Windows compatibility (testing only)
            response = requests.get(url, timeout=300, verify=False)
            response.raise_for_status()
            print(f"✓ Data downloaded from Pinata IPFS: {cid}")
            return response.content
        
        except requests.exceptions.RequestException as e:
            print(f"Error downloading from Pinata: {e}")
            raise
    
    def pin_by_cid(self, cid: str, pin_name: Optional[str] = None) -> bool:
        """
        Pin an existing IPFS CID to Pinata (if not already pinned).
        
        Args:
            cid: IPFS Content Identifier
            pin_name: Optional name for the pin
            
        Returns:
            True if successful
        """
        url = f"{self.pinata_api}/pinning/pinByHash"
        
        data = {
            "hashToPin": cid
        }
        
        if pin_name:
            data['pinataMetadata'] = {'name': pin_name}
        
        try:
            response = requests.post(
                url,
                json=data,
                headers=self.headers,
                timeout=60
            )
            response.raise_for_status()
            print(f"✓ Pinned CID to Pinata: {cid}")
            return True
        
        except requests.exceptions.RequestException as e:
            # If already pinned, that's okay
            if hasattr(e, 'response') and e.response is not None:
                if e.response.status_code == 409:  # Already pinned
                    print(f"  CID already pinned: {cid}")
                    return True
            print(f"Error pinning CID: {e}")
            raise
    
    def test_connection(self) -> bool:
        """
        Test connection to Pinata API.
        
        Returns:
            True if connection successful
        """
        url = f"{self.pinata_api}/data/testAuthentication"
        
        try:
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            print("✓ Pinata API connection successful")
            return True
        except Exception as e:
            print(f"✗ Pinata API connection failed: {e}")
            return False


def get_pinata_client(api_key: Optional[str] = None, 
                     api_secret: Optional[str] = None,
                     jwt: Optional[str] = None) -> PinataIPFS:
    """
    Create Pinata IPFS client from environment variables or provided credentials.
    
    Priority:
    1. Provided credentials (api_key/api_secret or jwt)
    2. Environment variables (PINATA_API_KEY, PINATA_API_SECRET, or PINATA_JWT)
    
    Returns:
        PinataIPFS client instance
    """
    # Try provided credentials first
    if jwt:
        return PinataIPFS(api_key="", api_secret="", jwt=jwt)
    
    if api_key and api_secret:
        return PinataIPFS(api_key=api_key, api_secret=api_secret)
    
    # Fall back to environment variables
    import os
    env_jwt = os.getenv('PINATA_JWT')
    env_key = os.getenv('PINATA_API_KEY')
    env_secret = os.getenv('PINATA_API_SECRET')
    
    if env_jwt:
        return PinataIPFS(api_key="", api_secret="", jwt=env_jwt)
    elif env_key and env_secret:
        return PinataIPFS(api_key=env_key, api_secret=env_secret)
    else:
        raise ValueError(
            "Pinata credentials not found. Provide api_key/api_secret or jwt, "
            "or set PINATA_API_KEY/PINATA_API_SECRET or PINATA_JWT environment variables"
        )

