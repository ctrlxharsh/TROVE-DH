from dataclasses import dataclass
from typing import List, Optional

@dataclass
class EncodedPacket:
    packet_index: int
    total_packets: int
    encoding_name: str
    start_token_index: int
    end_token_index: int
    total_bits: int
    bch_k: int
    bch_t: int
    message_capacity_bits: int
    token_ids: List[int]
    deltas: List[int]
    zigzag_values: List[int]
    serialized_bytes: bytes
    compressed_bytes: bytes
    framed_message_bits: List[int]
    bch_encoded_bits: List[int]
    use_delta_zigzag: bool = True

@dataclass
class EncodedPayload:
    payload: str
    encoding_name: str
    total_bits: int
    bch_k: int
    original_token_ids: List[int]
    packets: List[EncodedPacket]
    use_delta_zigzag: bool = True

@dataclass
class TokenBreakdown:
    index: int
    token_id: int
    text: str
    text_repr: str
    bytes_hex: str

@dataclass
class EncodingTrace:
    input_text: str
    token_ids: List[int]
    token_texts: List[str]
    deltas: List[int]
    zigzag_values: List[int]
    varint_bytes: bytes
    varint_byte_count: int
    compressed_bytes: bytes
    compression_ratio: float
    framed_message_bits: List[int]
    payload_bits_used: int
    capacity_bits: int
    bch_k: int
    bch_t: int
    bch_tiles: List[List[int]]
    final_bits: List[int]
    use_delta_zigzag: bool = True

@dataclass
class DecodingTrace:
    raw_bits: List[int]
    per_tile_bits: List[List[int]]
    bch_decoded_msg_bits: Optional[List[int]] = None
    compressed_bytes: Optional[bytes] = None
    decompressed_bytes: Optional[bytes] = None
    varint_values: Optional[List[int]] = None
    zigzag_decoded: Optional[List[int]] = None
    delta_decoded: Optional[List[int]] = None
    recovered_text: Optional[str] = None
    error_message: Optional[str] = None
    failed_stage: Optional[str] = None
