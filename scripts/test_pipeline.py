import torch
from lss_classes import CLIPResNetEmbedder, StegoSpreadSpectrumCLIP
from token_pipeline import encode_payload, decode_packet
from utils import bytes_to_bits, bits_to_bytes

def test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = CLIPResNetEmbedder(device=device)
    
    orig_tensor = torch.rand(1, 3, 1024, 1024, device=device)
    
    text = "Secret message!"
    total_bits = 512
    parity_bytes = 32
    encoded = encode_payload(text, encoding_name="cl100k_base", total_bits=total_bits, parity_bytes=parity_bytes, brotli_quality=11)
    bit_list = bytes_to_bits(encoded.packets[0].rs_codeword)
    token_bits = torch.tensor(bit_list, dtype=torch.float32, device=device)
    
    stego_algo = StegoSpreadSpectrumCLIP(epsilon=0.03, margin=0.15, num_steps=200, qualities=[100], total_bits=total_bits, device=device)
    best_acc, adv_tok = stego_algo.embed_bits(embedder, orig_tensor, token_bits)
    
    print(f"Embedding Acc: {best_acc}%")
    
    extracted = stego_algo.extract_bits(embedder, adv_tok)
    extracted_bytes = bits_to_bytes(extracted)
    
    try:
        dec = decode_packet(extracted_bytes, encoding_name="cl100k_base", parity_bytes=parity_bytes)
        print("Decoded:", dec)
    except Exception as e:
        print("Failed to decode:", e)

if __name__ == "__main__":
    test()
