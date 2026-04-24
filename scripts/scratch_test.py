import sys
import torch
from token_pipeline import encode_payload, decode_packet
from utils import bytes_to_bits, bits_to_bytes

def test():
    text = "Hello World! This is a test."
    total_bits = 512
    parity_bytes = 32
    
    encoded = encode_payload(text, encoding_name="cl100k_base", total_bits=total_bits, parity_bytes=parity_bytes, brotli_quality=11)
    
    rs_cw = encoded.packets[0].rs_codeword
    print(f"RS Codeword length: {len(rs_cw)} bytes")
    
    bit_list = bytes_to_bits(rs_cw)
    print(f"Bit list length: {len(bit_list)} bits")
    
    if len(bit_list) < total_bits:
        bit_list.extend([0] * (total_bits - len(bit_list)))
    elif len(bit_list) > total_bits:
        bit_list = bit_list[:total_bits]
        
    print(f"Padded bit list length: {len(bit_list)} bits")
    
    extracted_bytes = bits_to_bytes(bit_list)
    print(f"Extracted bytes length: {len(extracted_bytes)} bytes")
    
    try:
        decoded_text = decode_packet(extracted_bytes, encoding_name="cl100k_base", parity_bytes=parity_bytes)
        print(f"Decoded successfully: {decoded_text}")
    except Exception as e:
        print(f"Decode failed: {e}")

if __name__ == "__main__":
    test()
