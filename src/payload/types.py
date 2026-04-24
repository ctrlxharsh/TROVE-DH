from dataclasses import dataclass
from typing import List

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

@dataclass
class EncodedPayload:
    payload: str
    encoding_name: str
    total_bits: int
    bch_k: int
    original_token_ids: List[int]
    packets: List[EncodedPacket]

@dataclass
class TokenBreakdown:
    index: int
    token_id: int
    text: str
    text_repr: str
    bytes_hex: str
