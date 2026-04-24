import brotli
import tiktoken
import galois
import numpy as np
from typing import Sequence, List

from .types import TokenBreakdown
from src.utils.binary import bits_to_bytes
from src.utils.tile import NUM_TILES

BCH_N = 63
BITS_PER_TILE = 64
LENGTH_PREFIX_BYTES = 2
END_MARKER = 0

class PayloadDecoder:
    """Class-oriented decoder for the LSS Steganography pipeline."""

    @staticmethod
    def zigzag_decode(value: int) -> int:
        return (value >> 1) ^ -(value & 1)

    @staticmethod
    def delta_decode(values: Sequence[int]) -> List[int]:
        if not values:
            return []
        output = [values[0]]
        for delta in values[1:]:
            output.append(output[-1] + delta)
        return output

    @staticmethod
    def decode_varints_until_marker(data: bytes, marker: int) -> List[int]:
        values: List[int] = []
        value = 0
        shift = 0
        for byte in data:
            value |= (byte & 0x7F) << shift
            if byte & 0x80:
                shift += 7
                continue
            if value == marker:
                return values
            values.append(value)
            value = 0
            shift = 0
        raise ValueError("End marker was not found before the padded tail ended.")

    @classmethod
    def decode(
        cls,
        bch_bits: List[int],
        *,
        encoding_name: str,
        bch_k: int,
    ) -> str:
        try:
            bch = galois.BCH(BCH_N, bch_k)
        except Exception as e:
            raise ValueError(f"Invalid BCH parameter: {e}")
            
        encoder = tiktoken.get_encoding(encoding_name)
        
        tile_bits_list = [bch_bits[i:i+BITS_PER_TILE] for i in range(0, len(bch_bits), BITS_PER_TILE)]
        
        all_msg_bits = []
        for tile_bits in tile_bits_list:
            clean_tile_bits = [1 if b > 0.5 else 0 for b in tile_bits]
            codeword = np.array(clean_tile_bits[:63], dtype=int)
            try:
                decoded_msg = bch.decode(codeword)
                all_msg_bits.extend([int(b) for b in decoded_msg])
            except Exception:
                raise ValueError("BCH decode failed on one or more tiles.")
                
        message_bytes = bits_to_bytes(all_msg_bits)
        
        if len(message_bytes) < LENGTH_PREFIX_BYTES:
            raise ValueError("Decoded message too short.")
            
        compressed_length = int.from_bytes(message_bytes[:LENGTH_PREFIX_BYTES], "big")
        compressed = message_bytes[LENGTH_PREFIX_BYTES : LENGTH_PREFIX_BYTES + compressed_length]
        
        try:
            serialized = brotli.decompress(compressed)
        except Exception as e:
            raise ValueError(f"Brotli decompression failed: {e}")
            
        values = cls.decode_varints_until_marker(serialized, END_MARKER)
        recovered = [cls.zigzag_decode(value - 1) for value in values]
        token_ids = cls.delta_decode(recovered)
        
        if any(t < 0 or t > 250000 for t in token_ids):
            raise ValueError("Decoded token IDs are out of range (ECC/Brotli failure).")

        return encoder.decode(token_ids)

# For backward compatibility during refactoring
decode_packet = PayloadDecoder.decode
