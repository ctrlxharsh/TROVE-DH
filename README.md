# 🦕 DINOv2 Tiled Steganography with BCH Bit-Level ECC

A state-of-the-art steganography pipeline using **DINOv2 ViT-L/14** embeddings, **4×4 tiling**, and **BCH Error Correction** to hide compressed data inside 1024×1024 images with extreme robustness and perceptual transparency.

---

## 🧠 System Architecture: The Full Process

This pipeline operates in four distinct phases: **Payload Encoding**, **Latent Spread-Spectrum Embedding**, **Perceptual Masking**, and **Robust Extraction**.

### Phase 1: Payload Encoding (Text → Bits)

To maximize capacity and reliability, the secret message undergoes a multi-stage transformation:

1.  **Tokenization**: Text is converted into integers using the `cl100k_base` BPE tokenizer from `tiktoken`.
2.  **Delta Encoding**: To reduce the dynamic range of token IDs, we store only the differences:
    $$d_i = t_i - t_{i-1}, \quad t_0 = \text{initial token}$$
3.  **ZigZag Encoding**: Maps signed deltas to unsigned integers to optimize for Varint encoding:
    $$z_i = \begin{cases} 2d_i & \text{if } d_i \geq 0 \\ 2|d_i| - 1 & \text{if } d_i < 0 \end{cases}$$
4.  **Varint Encoding**: Variable-length integer encoding to minimize bit usage for small values.
5.  **Brotli Compression**: The resulting byte stream is compressed at max quality.
6.  **BCH(63, k) ECC**: The bit stream is split into 16 chunks. Each chunk is protected by a **BCH** (Bose-Chaudhuri-Hocquenghem) code. 
    *   **BCH Parameters**: $(n=63, k, t)$, where $t$ is the number of correctable bit-flips per tile.
    *   **Padding**: A 64th bit is added to each tile for alignment, totaling $16 \times 64 = 1024$ bits.

#### Full Implementation (from `token_pipeline.py`)
```python
def zigzag_encode(value: int) -> int:
    return value * 2 if value >= 0 else (-value * 2) - 1

def delta_encode(values: Sequence[int]) -> List[int]:
    if not values:
        return []
    output = [values[0]]
    for previous, current in zip(values, values[1:]):
        output.append(current - previous)
    return output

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

def _encode_token_chunk(
    token_ids: Sequence[int], *, encoding_name: str, start_token_index: int,
    packet_index: int, total_packets: int, bch_k: int, brotli_quality: int,
) -> EncodedPacket:
    bch = galois.BCH(BCH_N, bch_k)
    total_capacity_bits = NUM_TILES * bch_k
    
    chunk_token_ids = list(token_ids)
    deltas = delta_encode(chunk_token_ids)
    zigzag_values = [zigzag_encode(delta) + 1 for delta in deltas]
    
    stream = bytearray()
    for value in zigzag_values:
        stream.extend(encode_varint(value))
    stream.extend(encode_varint(END_MARKER))
    
    serialized = bytes(stream)
    compressed = brotli.compress(serialized, quality=brotli_quality)
    
    framed_message = len(compressed).to_bytes(LENGTH_PREFIX_BYTES, "big") + compressed
    framed_bits = bytes_to_bits(framed_message)
        
    # Pad to total capacity bits
    padding_bits = total_capacity_bits - len(framed_bits)
    if padding_bits > 0:
        framed_bits.extend([0] * padding_bits)
        
    # Split into 16 chunks of bch_k bits
    chunks = [framed_bits[i:i+bch_k] for i in range(0, total_capacity_bits, bch_k)]
    
    all_bch_bits = []
    for chunk in chunks:
        # BCH encode
        msg_array = np.array(chunk, dtype=int)
        codeword = bch.encode(msg_array)
        # Codeword is 63 bits. Pad 1 bit to reach 64.
        tile_bits = [int(b) for b in codeword] + [0]
        all_bch_bits.extend(tile_bits)
        
    return EncodedPacket(..., bch_encoded_bits=all_bch_bits)
```

---

### Phase 2: Latent Spread-Spectrum (LSS) Embedding

Instead of modifying pixels directly to represent bits, we optimize the image to align its **semantic features** with high-dimensional carrier vectors.

#### 1. Carrier Vector Generation
For each tile $t \in \{0, \dots, 15\}$, we generate a set of **orthogonal carrier vectors** $\mathbf{C}_t \in \mathbb{R}^{64 \times 1024}$:
$$\mathbf{C}_t \mathbf{C}_t^T = \mathbf{I}$$
Each vector $\mathbf{c}_j$ corresponds to one bit of the 64-bit payload for that tile.

#### 2. DINOv2 Feature Alignment
We use the 1024-dimensional `CLS` token from **DINOv2 ViT-L/14** as our latent representation $\mathbf{z} = f(\text{tile})$. The goal is to maximize the alignment between $\mathbf{z}$ and the carriers based on the bits $y_j \in \{-1, 1\}$:

$$s_j = \frac{\mathbf{c}_j \cdot \mathbf{z}}{\|\mathbf{c}_j\|_2 \|\mathbf{z}\|_2} \quad (\text{Cosine Similarity})$$

#### 3. Optimization Objective (Loss Function)
We use the Adam optimizer to minimize a **Margin-based Hinge Loss**:
$$L_{embed} = \frac{1}{64} \sum_{j=1}^{64} \max(0, m - s_j \cdot y_j)$$
*   **Margin ($m$)**: Typically $0.15$. Ensures the alignment is robust and not just barely above zero.
*   **Total Variation ($L_{TV}$)**: Added to ensure the perturbations are spatially smooth.
*   **EOT (Expectation Over Transformation)**: The loss is computed across the original image AND multiple **DiffJPEG** simulations to ensure JPEG robustness:
    $$L_{total} = \mathbb{E}_{q \in Q} [L_{embed}(\text{JPEG}_q(\mathbf{x}))]$$

#### Full Implementation (from `lss_classes.py`)
```python
# Carrier Initialization
torch.manual_seed(0)
self.C = torch.empty(NUM_TILES, bits_per_tile, 1024, device=device)
for t in range(NUM_TILES):
    torch.nn.init.orthogonal_(self.C[t])
self.C.requires_grad_(False)

# Optimization Objective
for step in range(self.num_steps):
    with torch.amp.autocast('cuda' if use_amp else 'cpu'):
        # STE 8-bit quantisation
        q8 = torch.round(rgb_adv * 255) / 255
        q_ste = q8.detach() - rgb_adv.detach() + rgb_adv

        total_loss = 0.0

        # Clean crop -> DINOv2
        emb_c = embedder.get_embeddings_grad(q_ste)
        sim_c = torch.matmul(C_n, emb_c.squeeze())
        total_loss += torch.mean(torch.clamp(self.margin - sim_c * bipolar, min=0))

        # EOT: JPEG simulate the crop, re-embed
        for dj in self.diff_jpegs:
            emb_j = embedder.get_embeddings_grad(dj(q_ste))
            sim_j = torch.matmul(C_n, emb_j.squeeze())
            total_loss += torch.mean(torch.clamp(self.margin - sim_j * bipolar, min=0))

        embed_loss = total_loss / (len(self.diff_jpegs) + 1)

        tv_h = torch.mean(torch.abs(rgb_adv[:, :, 1:, :] - rgb_adv[:, :, :-1, :]))
        tv_w = torch.mean(torch.abs(rgb_adv[:, :, :, 1:] - rgb_adv[:, :, :, :-1]))
        loss = embed_loss + 0.01 * (tv_h + tv_w)

    opt.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([rgb_adv], 0.1)
    scaler.step(opt)
    scaler.update()
```

---

### Phase 3: Perceptual Transparency & Masking

To keep the changes invisible to the human eye, we apply a **Dual-Masking Strategy** combined with spatial isolation.

#### 1. 4×4 Tile-Grid & Guard Ring
*   **Global Resolution**: 1024×1024 image.
*   **Tile Size**: 256×256 pixels.
*   **Center Crop**: We only optimize the **224×224 center** of each tile.
*   **Guard Ring**: A 16-pixel border around each tile is left **perfectly untouched**. This ensures the global image structure and seams remain stable.

#### 2. Texture Mask (Variance-Aware)
Based on local variance, noise is hidden in busy areas (high variance) and suppressed in flat areas (sky, walls):
$$\sigma^2(\mathbf{x}) = \text{AvgPool}(\mathbf{x}^2, 5) - (\text{AvgPool}(\mathbf{x}, 5))^2$$
$$M_{tex} = 0.1 + 0.9 \cdot \frac{\sigma^2(\mathbf{x})}{\max(\sigma^2)}$$

#### 3. Luminance Mask (Weber's Law)
The human eye is most sensitive to changes in mid-tones ($l \approx 0.5$). We allow more budget in deep shadows and bright highlights:
$$M_{lum} = 1.0 + 2.0 \cdot |l - 0.5|$$

#### 4. Edge Feathering
A linear/cosine taper is applied to the 16-pixel boundary of the 224×224 crop to eliminate "ghost square" artifacts:
$$M_{feather} = \text{Smooth taper from 0 to 1 at crop edges}$$

#### 5. Final Effective Budget
The maximum allowed perturbation for any pixel is:
$$|\mathbf{x}_{stego} - \mathbf{x}_{orig}| \leq \epsilon \cdot M_{tex} \cdot M_{lum} \cdot M_{feather}$$

#### Full Implementation (from `lss_classes.py`)
```python
def crop_center(tile: torch.Tensor) -> torch.Tensor:
    o = CROP_OFFSET # 16 pixels
    return tile[:, :, o:o + CROP_SIZE, o:o + CROP_SIZE]

def paste_center(tile: torch.Tensor, crop: torch.Tensor) -> torch.Tensor:
    o = CROP_OFFSET
    out = tile.clone()
    out[:, :, o:o + CROP_SIZE, o:o + CROP_SIZE] = crop
    return out

# Inside optimization loop:

# Texture mask computed on the crop
pool = torch.nn.AvgPool2d(5, 1, 2)
m = pool(orig_crop)
ms = pool(orig_crop ** 2)
var = (ms - m ** 2).sum(1, keepdim=True)
var = var / (var.max() + 1e-8)
tex_mask = 0.1 + 0.9 * var

# Luminance Sensitivity Mask (Weber's Law)
lum = orig_crop.mean(dim=1, keepdim=True)
lum_mask = 1.0 + 2.0 * torch.abs(lum - 0.5)

# Edge Feathering
f_width = 16
feather = torch.ones((1, 1, CROP_SIZE, CROP_SIZE), device=self.device)
taper = torch.linspace(0, 1, f_width, device=self.device)
# Apply taper to all 4 sides
feather[:, :, :f_width, :] *= taper.view(1, 1, f_width, 1)
feather[:, :, -f_width:, :] *= taper.flip(0).view(1, 1, f_width, 1)
feather[:, :, :, :f_width] *= taper.view(1, 1, 1, f_width)
feather[:, :, :, -f_width:] *= taper.flip(0).view(1, 1, 1, f_width)

# Applying effective budget
with torch.no_grad():
    diff = rgb_adv - orig_crop
    local_eps = self.epsilon * tex_mask * lum_mask * feather
    diff = torch.clamp(diff, -local_eps, local_eps)
    rgb_adv.copy_(torch.clamp(orig_crop + diff, 0.0, 1.0))
```

---

### Phase 4: Extraction & Recovery

1.  **Tile Splitting**: The received stego image is split into 16 tiles.
2.  **Crop Extraction**: The 224×224 center crops are extracted (discarding the guard rings).
3.  **DINOv2 Embedding**: Each crop is passed through DINOv2 to get $\mathbf{z}_{stego}$.
4.  **Bit Projection**:
    $$\hat{b}_j = \begin{cases} 1 & \text{if } (\text{normalize}(\mathbf{c}_j) \cdot \mathbf{z}_{stego}) > 0 \\ 0 & \text{otherwise} \end{cases}$$
5.  **BCH Decoding**: Each 63-bit block is decoded via the BCH algorithm, correcting up to $t$ errors.
6.  **Reconstruction**: Brotli decompress → Varint decode → ZigZag decode → Delta decode → Tiktoken decode → **Original Text**.

#### Full Implementation
```python
def extract_bits(self, embedder: DINOv2TileEmbedder, stego_rgb: torch.Tensor) -> torch.Tensor:
    tiles = image_to_tiles(stego_rgb)
    all_dec = []
    with torch.no_grad():
        for t in range(NUM_TILES):
            # Extract the same 224x224 centre crop that was used during embedding
            crop = crop_center(tiles[t].unsqueeze(0))
            emb = embedder.get_embeddings(crop)
            C_n = F.normalize(self.C[t], p=2, dim=1)
            sim = torch.matmul(C_n, emb.squeeze())
            dec = (sim > 0).int()
            all_dec.append(dec)
    return torch.cat(all_dec, dim=0)

def decode_packet(bch_bits: List[int], *, encoding_name: str, bch_k: int) -> str:
    bch = galois.BCH(BCH_N, bch_k)
    encoder = tiktoken.get_encoding(encoding_name)
    
    tile_bits_list = [bch_bits[i:i+BITS_PER_TILE] for i in range(0, len(bch_bits), BITS_PER_TILE)]
    all_msg_bits = []
    
    for tile_bits in tile_bits_list:
        clean_tile_bits = [1 if b > 0.5 else 0 for b in tile_bits]
        codeword = np.array(clean_tile_bits[:63], dtype=int)
        decoded_msg = bch.decode(codeword)
        all_msg_bits.extend([int(b) for b in decoded_msg])
            
    message_bytes = bits_to_bytes(all_msg_bits)
    compressed_length = int.from_bytes(message_bytes[:LENGTH_PREFIX_BYTES], "big")
    compressed = message_bytes[LENGTH_PREFIX_BYTES : LENGTH_PREFIX_BYTES + compressed_length]
    
    serialized = brotli.decompress(compressed)
    values = decode_varints_until_marker(serialized, END_MARKER)
    recovered = [zigzag_decode(value - 1) for value in values]
    token_ids = delta_decode(recovered)
    
    return encoder.decode(token_ids)
```

---

## 🚀 How to Run

1.  **Install Dependencies**:
    ```bash
    pip install torch torchvision pillow brotli tiktoken galois streamlit numpy
    ```

2.  **Launch the UI**:
    ```bash
    streamlit run app.py
    ```

---

## 📊 Summary of Parameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| **Epsilon ($\epsilon$)** | $0.15$ | Global maximum pixel perturbation budget. |
| **Margin ($m$)** | $0.15$ | Target cosine similarity for bit alignment. |
| **BCH $k$** | $30$ | Message bits per tile (BCH-63). Total payload = $16 \times k$. |
| **BCH $t$** | $6$ | Max bit errors correctable per tile. |
| **Tiles** | $16$ | $4 \times 4$ grid on $1024 \times 1024$ image. |
| **Optimizer** | Adam | 1000 steps per tile (with early stopping). |



# 🦖 Deep Dive: DINOv2 Tiled Steganography Technical Report
## 1. Phase 1: Advanced Payload Pre-processing
The goal of this phase is to transform raw text into the most compact and resilient bitstream possible.
### 1.1. Tokenization & Numerical Prep
- **Tiktoken (cl100k_base)**: We use OpenAI's BPE tokenizer because it is highly efficient at representing common English sub-words as single integers, significantly reducing the "raw" data size before compression even begins.
- **Delta & ZigZag Encoding**: Standard integers can be large. By storing the *difference* between tokens (Delta) and mapping those differences to unsigned integers (ZigZag), we create a stream of small, positive numbers.
- **Varint**: These small numbers are then encoded using Variable-length Integers, where small values (like 1-10) take only a few bits, whereas large values take more. This "numerical compression" makes the subsequent Brotli stage much more effective.
### 1.2. Error Correction: BCH(63, k)
In steganography, JPEG compression causes **bit-flips**, not **byte-erasures**. 
- **The Problem with Reed-Solomon**: RS codes operate on bytes. If a single bit in an 8-bit byte flips, the entire byte is lost.
- **The BCH Advantage**: BCH codes operate directly on bits. We use a $(63, k)$ code, where $k$ is the message size. If we set $k=30$, we can correct up to **6 bit-flips** per tile. Since each tile is processed independently, a failure in one "noisy" part of the image doesn't corrupt the rest of the message.
---
## 2. Phase 2: Carrier-Based Latent Spread-Spectrum (LSS)
This is the "heart" of the algorithm, moving steganography from the pixel domain to the semantic domain.
### 2.1. DINOv2: The Semantic Foundation
Pixel-based methods (like LSB) are easily destroyed by JPEG. DINOv2 ViT-L/14 extracts a 1024-dimensional `CLS` token that represents the **concept** of the image. JPEG might change the color of a few pixels, but it rarely changes the fact that the image contains a "cat" or a "tree." By hiding data in this "meaning" space, we achieve extreme robustness.
### 2.2. Orthogonal Carrier Projections
We generate 64 vectors in 1024-dimensional space that are perfectly perpendicular (orthogonal) to each other. 
- To embed a `1`, we push the DINOv2 feature vector $\mathbf{z}$ *towards* that carrier vector.
- To embed a `0`, we push $\mathbf{z}$ *away* from it (towards its negative).
Because the vectors are orthogonal, pushing the image to represent one bit doesn't interfere with the other 63 bits in that same tile.
### 2.3. The EOT (Expectation Over Transformation) Loop
To survive JPEG, the image must be "born" robust. During the 1000-step optimization:
1. We take the current stego image.
2. We simulate JPEG compression at various qualities (e.g., 50, 70, 90) using a **differentiable JPEG** layer.
3. We calculate the loss on all these "corrupted" versions simultaneously.
4. The optimizer is forced to find a perturbation that is recognizable to DINOv2 **regardless** of whether it's compressed or not.
---
## 3. Phase 3: The Perceptual Masking Engine
Steganography is useless if the image looks "noisy." We use human biology to hide our tracks.
### 3.1. Spatial Isolation (Guard Rings)
A major issue with tiled steganography is "seam artifacts"—visible lines where tiles meet. We solve this by:
- Dividing the 1024x1024 image into 256x256 tiles.
- Only allowing changes in the 224x224 center.
- The 16-pixel border around every tile is **bit-perfectly identical** to the original. This guarantees the image doesn't "break" at the edges.
### 3.2. Texture Masking
The human eye is an edge-detector. In smooth areas (like a clear blue sky), we can see even a 1/255 change in color. In busy areas (like a field of grass), we can add significant noise without anyone noticing. Our **Variance Mask** calculates the "busyness" of every pixel and scales the embedding strength ($\epsilon$) accordingly.
### 3.3. Luminance Masking (Weber’s Law)
This is based on the biological fact that we are most sensitive to changes in mid-tones. We can hide much more data in the very dark shadows or very bright highlights of an image. The **Luminance Mask** automatically reduces the "noise budget" in the mid-grays.
---
## 4. Phase 4: Extraction
Extraction is a simple feed-forward pass:
1. Split the image into tiles.
2. Run each tile through DINOv2.
3. Project the resulting 1024-d vector onto the 64 carriers.
4. If the projection is positive, the bit is `1`.
5. Run the bits through the BCH decoder to fix any JPEG-induced errors.
6. Decompress and decode the text.