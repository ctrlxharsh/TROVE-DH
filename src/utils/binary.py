import torch

def bytes_to_bits(byte_data: bytes) -> list[int]:
    """Converts a bytes object into a list of bits (0s and 1s)."""
    bits = []
    for b in byte_data:
        for i in range(8):
            bits.append((b >> (7 - i)) & 1)
    return bits

def bits_to_bytes(bit_list: list[int] | torch.Tensor) -> bytes:
    """Converts a sequence of bits (0s and 1s) back to bytes."""
    if isinstance(bit_list, torch.Tensor):
        bit_list = bit_list.tolist()
    
    byte_data = bytearray()
    for i in range(0, len(bit_list), 8):
        b = 0
        for j in range(8):
            if i + j < len(bit_list):
                b |= (int(bit_list[i + j]) << (7 - j))
        byte_data.append(b)
    return bytes(byte_data)
