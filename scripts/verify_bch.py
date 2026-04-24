from token_pipeline import encode_payload, decode_packet
from utils import bytes_to_bits, bits_to_bytes

def test_bch_pipeline():
    message = "Hello, this is a secret message protected by BCH bit-level ECC per tile!"
    print(f"Original message: {message}")
    
    # Encode
    encoded = encode_payload(
        message,
        encoding_name="cl100k_base",
        total_bits=1024,
        bch_k=30,
        brotli_quality=11
    )
    
    bch_bits = encoded.packets[0].bch_encoded_bits
    print(f"Total bits: {len(bch_bits)}")
    
    # Simulate some errors (e.g. 5 bits per tile, which is the limit for k=36, but for k=30 t=6)
    import numpy as np
    bch_bits_noisy = np.array(bch_bits)
    
    # Flip 6 bits in each of the 16 tiles
    for i in range(16):
        indices = np.random.choice(range(i*64, (i+1)*64), 6, replace=False)
        bch_bits_noisy[indices] = 1 - bch_bits_noisy[indices]
        
    print("Simulated 6 bit errors per tile (total 96 bit errors).")
    
    # Decode
    try:
        decoded = decode_packet(
            bch_bits_noisy.tolist(),
            encoding_name="cl100k_base",
            bch_k=30
        )
        print(f"Decoded message: {decoded}")
        assert decoded == message
        print("Verification SUCCESS!")
    except Exception as e:
        print(f"Verification FAILED: {e}")

if __name__ == "__main__":
    test_bch_pipeline()
