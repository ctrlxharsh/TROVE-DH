import brotli
import tiktoken
import galois
import numpy as np
from typing import Sequence, List

from .types import EncodedPacket, EncodedPayload
from src.utils.binary import bytes_to_bits
from src.utils.tile import NUM_TILES

BCH_N = 63
BITS_PER_TILE = 64
LENGTH_PREFIX_BYTES = 2
END_MARKER = 0

class PayloadEncoder:
    """Class-oriented encoder for the LSS Steganography pipeline."""

    @staticmethod
    def zigzag_encode(value: int) -> int:
        return value * 2 if value >= 0 else (-value * 2) - 1

    @staticmethod
    def delta_encode(values: Sequence[int]) -> List[int]:
        if not values:
            return []
        output = [values[0]]
        for previous, current in zip(values, values[1:]):
            output.append(current - previous)
        return output

    @staticmethod
    def encode_varint(value: int) -> bytes:
        if value < 0:
            raise ValueError("Varint values must be unsigned.")
        output = bytearray()
        while True:
            byte = value & 0x7F
            value >>= 7
            if value:
                output.append(byte | 0x80)
            else:
                output.append(byte)
                return bytes(output)

    @classmethod
    def _encode_token_chunk(
        cls,
        token_ids: Sequence[int],
        *,
        encoding_name: str,
        start_token_index: int,
        packet_index: int,
        total_packets: int,
        bch_k: int,
        brotli_quality: int,
        use_delta_zigzag: bool = True,
    ) -> EncodedPacket:
        try:
            bch = galois.BCH(BCH_N, bch_k)
        except Exception as e:
            raise ValueError(f"Invalid BCH(63, k) parameter: k={bch_k}. Error: {e}")

        total_capacity_bits = NUM_TILES * bch_k
        
        chunk_token_ids = list(token_ids)
        
        if use_delta_zigzag:
            deltas = cls.delta_encode(chunk_token_ids)
            zigzag_values = [cls.zigzag_encode(delta) + 1 for delta in deltas]
            values_to_encode = zigzag_values
        else:
            deltas = []
            zigzag_values = []
            values_to_encode = chunk_token_ids
        
        stream = bytearray()
        for value in values_to_encode:
            stream.extend(cls.encode_varint(value))
        stream.extend(cls.encode_varint(END_MARKER))
        
        serialized = bytes(stream)
        compressed = brotli.compress(serialized, quality=brotli_quality)
        
        framed_message = len(compressed).to_bytes(LENGTH_PREFIX_BYTES, "big") + compressed
        framed_bits = bytes_to_bits(framed_message)
        
        if len(framed_bits) > total_capacity_bits:
            raise ValueError(
                f"Payload too large for BCH capacity. Used {len(framed_bits)} bits, "
                f"max {total_capacity_bits} bits."
            )
            
        padding_bits = total_capacity_bits - len(framed_bits)
        if padding_bits > 0:
            framed_bits.extend([0] * padding_bits)
            
        chunks = [framed_bits[i:i+bch_k] for i in range(0, total_capacity_bits, bch_k)]
        
        all_bch_bits = []
        for chunk in chunks:
            msg_array = np.array(chunk, dtype=int)
            codeword = bch.encode(msg_array)
            tile_bits = [int(b) for b in codeword] + [0]
            all_bch_bits.extend(tile_bits)
            
        return EncodedPacket(
            packet_index=packet_index,
            total_packets=total_packets,
            encoding_name=encoding_name,
            start_token_index=start_token_index,
            end_token_index=start_token_index + len(chunk_token_ids),
            total_bits=NUM_TILES * BITS_PER_TILE,
            bch_k=bch_k,
            bch_t=bch.t,
            message_capacity_bits=total_capacity_bits,
            token_ids=chunk_token_ids,
            deltas=deltas,
            zigzag_values=zigzag_values,
            serialized_bytes=serialized,
            compressed_bytes=compressed,
            framed_message_bits=framed_bits,
            bch_encoded_bits=all_bch_bits,
            use_delta_zigzag=use_delta_zigzag,
        )

    @classmethod
    def encode(
        cls,
        payload: str,
        *,
        encoding_name: str,
        total_bits: int, 
        bch_k: int,
        brotli_quality: int,
        use_delta_zigzag: bool = True,
    ) -> EncodedPayload:
        encoder = tiktoken.get_encoding(encoding_name)
        original_token_ids = encoder.encode(payload)
        
        packet = cls._encode_token_chunk(
            original_token_ids,
            encoding_name=encoding_name,
            start_token_index=0,
            packet_index=1,
            total_packets=1,
            bch_k=bch_k,
            brotli_quality=brotli_quality,
            use_delta_zigzag=use_delta_zigzag,
        )
        
        return EncodedPayload(
            payload=payload,
            encoding_name=encoding_name,
            total_bits=NUM_TILES * BITS_PER_TILE,
            bch_k=bch_k,
            original_token_ids=original_token_ids,
            packets=[packet],
            use_delta_zigzag=use_delta_zigzag,
        )

    @classmethod
    def encode_with_trace(
        cls,
        payload: str,
        *,
        encoding_name: str,
        total_bits: int,
        bch_k: int,
        brotli_quality: int,
        use_delta_zigzag: bool = True,
    ) -> tuple[EncodedPayload, 'EncodingTrace']:
        """Encode and return both the payload AND a full trace of intermediates."""
        from .types import EncodingTrace
        
        encoder = tiktoken.get_encoding(encoding_name)
        original_token_ids = encoder.encode(payload)
        token_texts = [encoder.decode([tid]) for tid in original_token_ids]

        # Run normal encode
        result = cls.encode(
            payload, 
            encoding_name=encoding_name,
            total_bits=total_bits, 
            bch_k=bch_k,
            brotli_quality=brotli_quality,
            use_delta_zigzag=use_delta_zigzag,
        )
        pkt = result.packets[0]

        # Build per-tile BCH bit groups (16 × 64)
        bch_tiles = [pkt.bch_encoded_bits[i:i+64] for i in range(0, len(pkt.bch_encoded_bits), 64)]

        # Calculate payload_bits_used (before padding)
        # framed_message = len(compressed).to_bytes(LENGTH_PREFIX_BYTES, "big") + compressed
        # bits = len(framed_message) * 8
        payload_bits_used = (len(pkt.compressed_bytes) + LENGTH_PREFIX_BYTES) * 8

        trace = EncodingTrace(
            input_text=payload,
            token_ids=original_token_ids,
            token_texts=token_texts,
            deltas=pkt.deltas,
            zigzag_values=pkt.zigzag_values,
            varint_bytes=pkt.serialized_bytes,
            varint_byte_count=len(pkt.serialized_bytes),
            compressed_bytes=pkt.compressed_bytes,
            compression_ratio=len(pkt.serialized_bytes) / max(len(pkt.compressed_bytes), 1),
            framed_message_bits=pkt.framed_message_bits,
            payload_bits_used=payload_bits_used,
            capacity_bits=NUM_TILES * bch_k,
            bch_k=bch_k,
            bch_t=pkt.bch_t,
            bch_tiles=bch_tiles,
            final_bits=pkt.bch_encoded_bits,
            use_delta_zigzag=use_delta_zigzag,
        )
        return result, trace

# For backward compatibility during refactoring
encode_payload = PayloadEncoder.encode
