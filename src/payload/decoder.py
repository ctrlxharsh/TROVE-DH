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
        use_delta_zigzag: bool = True,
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
        
        if use_delta_zigzag:
            recovered = [cls.zigzag_decode(value - 1) for value in values]
            token_ids = cls.delta_decode(recovered)
        else:
            token_ids = values
        
        if any(t < 0 or t > 250000 for t in token_ids):
            raise ValueError("Decoded token IDs are out of range (ECC/Brotli failure).")

        return encoder.decode(token_ids)

    @classmethod
    def decode_with_trace(
        cls,
        bch_bits: List[int],
        *,
        encoding_name: str,
        bch_k: int,
        use_delta_zigzag: bool = True,
    ) -> 'DecodingTrace':
        """Decode and capture every intermediate for visualization, handling partial failures."""
        from .types import DecodingTrace
        
        trace = DecodingTrace(
            raw_bits=bch_bits,
            per_tile_bits=[bch_bits[i:i+BITS_PER_TILE] for i in range(0, len(bch_bits), BITS_PER_TILE)]
        )

        try:
            bch = galois.BCH(BCH_N, bch_k)
        except Exception as e:
            trace.failed_stage = "BCH Initialization"
            trace.error_message = str(e)
            return trace
            
        encoder = tiktoken.get_encoding(encoding_name)
        
        all_msg_bits = []
        for i, tile_bits in enumerate(trace.per_tile_bits):
            clean_tile_bits = [1 if b > 0.5 else 0 for b in tile_bits]
            codeword = np.array(clean_tile_bits[:63], dtype=int)
            try:
                decoded_msg = bch.decode(codeword)
                all_msg_bits.extend([int(b) for b in decoded_msg])
            except Exception as e:
                trace.failed_stage = f"BCH Decode (Tile {i+1})"
                trace.error_message = f"BCH decoding failed: {e}"
                trace.bch_decoded_msg_bits = all_msg_bits
                return trace
        
        trace.bch_decoded_msg_bits = all_msg_bits
        message_bytes = bits_to_bytes(all_msg_bits)
        
        if len(message_bytes) < LENGTH_PREFIX_BYTES:
            trace.failed_stage = "Message Framing"
            trace.error_message = "Decoded message too short for length prefix."
            return trace
            
        compressed_length = int.from_bytes(message_bytes[:LENGTH_PREFIX_BYTES], "big")
        compressed = message_bytes[LENGTH_PREFIX_BYTES : LENGTH_PREFIX_BYTES + compressed_length]
        trace.compressed_bytes = compressed
        
        try:
            serialized = brotli.decompress(compressed)
            trace.decompressed_bytes = serialized
        except Exception as e:
            trace.failed_stage = "Brotli Decompression"
            trace.error_message = f"Brotli decompression failed: {e}"
            return trace
            
        try:
            values = cls.decode_varints_until_marker(serialized, END_MARKER)
            trace.varint_values = values
            
            if use_delta_zigzag:
                recovered = [cls.zigzag_decode(value - 1) for value in values]
                trace.zigzag_decoded = recovered
                token_ids = cls.delta_decode(recovered)
            else:
                trace.zigzag_decoded = []
                token_ids = values
                
            trace.delta_decoded = token_ids
            recovered_text = encoder.decode(token_ids)
            trace.recovered_text = recovered_text
        except Exception as e:
            trace.failed_stage = "Numerical/Token Decoding"
            trace.error_message = f"Error during token reconstruction: {e}"
            return trace

        return trace

# For backward compatibility during refactoring
decode_packet = PayloadDecoder.decode
