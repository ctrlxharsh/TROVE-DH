import io
import math
import time
import torch
import torchvision.transforms as T
from PIL import Image
import streamlit as st
import numpy as np
import pandas as pd

from src.models import DINOv2TileEmbedder
from src.steganography import StegoSpreadSpectrumDINO
from src.utils import NUM_TILES, TILE_SIZE, GRID_SIDE
from src.payload import PayloadEncoder, PayloadDecoder

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DINOv2 Tile Steganography (BCH)",
    page_icon="🦕",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# Minimal custom CSS for a dark premium look
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.metric-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid #0f3460;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 6px 0;
}
.tile-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
}
.tile-cell {
    background: #0f3460;
    border-radius: 8px;
    padding: 8px;
    text-align: center;
    font-size: 0.75rem;
    font-weight: 600;
}
.tile-cell.done   { background: linear-gradient(135deg, #1a472a, #2d6a4f); color: #95d5b2; }
.tile-cell.active { background: linear-gradient(135deg, #7b2d00, #e85d04); color: #fff; }
.tile-cell.wait   { background: #1c2a3a; color: #6c8ebf; }
</style>
""", unsafe_allow_html=True)

st.title("🦕 DINOv2 Tile Steganography (BCH)")
st.markdown(
    "Embed hidden information into 1024 × 1024 images using "
    "**DINOv2 ViT-L/14** (1024-d) with a **4 × 4 tile grid**. "
    "Each 256 × 256 tile independently carries its bit-slice via "
    "Latent Spread-Spectrum (LSS) optimisation, protected by **bit-level BCH ECC** per tile."
)

# ─────────────────────────────────────────────────────────────────────────────
# Model loader (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading DINOv2 ViT-L/14 …")
def load_embedder():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return DINOv2TileEmbedder(device=device), device

embedder, device = load_embedder()

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    return T.ToPILImage()(tensor.squeeze(0).cpu().clamp(0, 1))

def pil_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    return T.ToTensor()(pil_img).unsqueeze(0).to(device)

def compress_jpeg(tensor: torch.Tensor, quality: int = 90) -> torch.Tensor:
    pil = tensor_to_pil(tensor)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality, subsampling=0)
    buf.seek(0)
    return pil_to_tensor(Image.open(buf).convert("RGB"))

# BCH(63, k, t) valid values
BCH_CODES = {
    57: 1, 51: 2, 45: 3, 39: 4, 36: 5, 30: 6, 24: 7, 18: 10, 16: 11, 10: 13, 7: 15, 1: 31
}

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar – Configuration
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️  Configuration")

st.sidebar.info("Total bits fixed at 1024 (16 tiles × 64 bits)")

bch_k = st.sidebar.select_slider(
    "BCH Message Bits (k) per tile",
    options=sorted(list(BCH_CODES.keys()), reverse=True),
    value=30,
    help="Number of payload bits per tile. The remaining bits are used for error correction (BCH)."
)
bch_t = BCH_CODES[bch_k]

payload_bits_per_tile = bch_k
total_payload_bits = payload_bits_per_tile * NUM_TILES

epsilon = st.sidebar.slider("Epsilon (max perturbation)", 0.01, 0.30, 0.15, 0.01)
margin  = st.sidebar.slider("Margin (cosine target)",     0.05, 0.50, 0.15, 0.01)
brotli_q = st.sidebar.slider("Brotli compression quality", 0, 11, 11)
use_delta_zigzag = st.sidebar.checkbox("Enable Delta/ZigZag Encoding", value=True)
qualities_str = st.sidebar.text_input("EOT JPEG qualities (comma-sep)", "50,70,90")
try:
    eot_qualities = [int(q.strip()) for q in qualities_str.split(",")]
except Exception:
    eot_qualities = [50, 70, 90]

# ─────────────────────────────────────────────────────────────────────────────
# Capacity breakdown panel (always visible)
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Capacity Breakdown")
st.sidebar.markdown(f"""
| | Value |
|---|---|
| **Tiles** | {NUM_TILES} × {TILE_SIZE}px |
| **BCH Code** | BCH(63, {bch_k}, t={bch_t}) |
| **Errors Correctable** | {bch_t} bits / tile |
| **Payload per tile** | {payload_bits_per_tile} bits |
| **Total payload** | **{total_payload_bits} bits** ({total_payload_bits // 8} B) |
""")

# ─────────────────────────────────────────────────────────────────────────────
# Main area – upload + message
# ─────────────────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload a cover image (will be used at 1024 × 1024)", type=["png","jpg","jpeg"])
secret_text   = st.text_area("Secret message", "Type your secret message here.")

# Live size preview
if secret_text:
    try:
        preview_enc = PayloadEncoder.encode(
            secret_text,
            encoding_name="cl100k_base",
            total_bits=1024,
            bch_k=bch_k,
            brotli_quality=brotli_q,
            use_delta_zigzag=use_delta_zigzag,
        )
        # Length-prefixed framed message bits
        used_bits = len(preview_enc.packets[0].framed_message_bits)
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Total capacity", f"{total_payload_bits} bits")
        with col_b:
            st.metric("Message uses", f"{used_bits} bits")
        with col_c:
            headroom = total_payload_bits - used_bits
            st.metric("Headroom", f"{max(0, headroom)} bits",
                      delta=f"{'OK' if headroom >= 0 else 'OVERFLOW'}",
                      delta_color="normal" if headroom >= 0 else "inverse")
        if headroom < 0:
            st.error("⚠️ Message too large. Decrease BCH k or shorten the message.")
    except Exception as e:
        if "too large" in str(e).lower():
            st.error("⚠️ Message too large for current settings.")
        else:
            st.warning(f"Preview error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline (triggered by button)
# ─────────────────────────────────────────────────────────────────────────────
if uploaded_file and secret_text:
    col_img1, col_img2 = st.columns(2)

    orig_pil = Image.open(uploaded_file).convert("RGB").resize((1024, 1024), Image.LANCZOS)
    with col_img1:
        st.subheader("Original image")
        st.image(orig_pil, use_container_width=True)

    if st.button("🚀 Run Tile-Based DINOv2 Steganography"):

        # ── Step 1: Encode payload into a flat bit stream ──────────────────
        st.subheader("Step 1 — Payload Encoding (Text → 1024 bits)")

        try:
            encoded, trace = PayloadEncoder.encode_with_trace(
                secret_text,
                encoding_name="cl100k_base",
                total_bits=1024,
                bch_k=bch_k,
                brotli_quality=brotli_q,
                use_delta_zigzag=use_delta_zigzag,
            )
            all_bits = encoded.packets[0].bch_encoded_bits
            bit_tensor = torch.tensor(all_bits, dtype=torch.float32, device=device)

            # ── Step 1.1: Tokenization ──
            with st.expander("① Tokenization — Text → Token IDs", expanded=True):
                st.markdown("The input text is split into sub-word tokens using the `cl100k_base` BPE tokenizer.")
                df_tok = pd.DataFrame({
                    "Index": range(len(trace.token_ids)),
                    "Token Text": trace.token_texts,
                    "Token ID": trace.token_ids,
                })
                st.dataframe(df_tok, use_container_width=True, hide_index=True)
                st.caption(f"Total tokens: {len(trace.token_ids)}")

            # ── Step 1.2: Delta Encoding ──
            if use_delta_zigzag:
                with st.expander("② Delta Encoding — Token IDs → Deltas"):
                    st.markdown(r"Stores differences: $d_i = t_i - t_{i-1}$, with $d_0 = t_0$.")
                    df_delta = pd.DataFrame({
                        "Index": range(len(trace.deltas)),
                        "Token ID (tᵢ)": trace.token_ids,
                        "Delta (dᵢ)": trace.deltas,
                    })
                    st.dataframe(df_delta, use_container_width=True, hide_index=True)

                # ── Step 1.3: ZigZag Encoding ──
                with st.expander("③ ZigZag Encoding — Signed Deltas → Unsigned"):
                    st.markdown(r"Maps signed deltas to unsigned: $z = 2d$ if $d \geq 0$, else $z = 2|d| - 1$. Then +1 offset.")
                    df_zz = pd.DataFrame({
                        "Index": range(len(trace.zigzag_values)),
                        "Delta": trace.deltas,
                        "ZigZag Value": trace.zigzag_values,
                    })
                    st.dataframe(df_zz, use_container_width=True, hide_index=True)
            else:
                st.info("ℹ️ Delta and ZigZag encoding skipped.")

            # ── Step 1.4: Varint Encoding ──
            with st.expander("④ Varint Encoding — Integers → Variable-Length Bytes"):
                st.markdown("Each zigzag value is encoded using variable-length integers (small values = fewer bytes).")
                st.code(trace.varint_bytes.hex(), language="text")
                st.metric("Varint stream size", f"{trace.varint_byte_count} bytes")

            # ── Step 1.5: Brotli Compression ──
            with st.expander("⑤ Brotli Compression"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Before compression", f"{trace.varint_byte_count} bytes")
                with col2:
                    st.metric("After compression", f"{len(trace.compressed_bytes)} bytes")
                with col3:
                    st.metric("Compression ratio", f"{trace.compression_ratio:.2f}×")
                st.code(trace.compressed_bytes.hex(), language="text")

            # ── Step 1.6: BCH ECC ──
            with st.expander("⑥ BCH(63, k) Error Correction → 1024 bits"):
                st.markdown(f"**BCH Parameters:** n=63, k={trace.bch_k}, t={trace.bch_t}")
                st.markdown(f"Payload bits used: **{trace.payload_bits_used}** / {trace.capacity_bits} capacity bits")
                st.markdown("Each of the 16 tiles gets a 63-bit BCH codeword + 1 padding bit = **64 bits/tile**:")
                for t_idx, tile_bits in enumerate(trace.bch_tiles):
                    bit_str = ''.join(str(b) for b in tile_bits)
                    st.text(f"Tile {t_idx+1:2d}: {bit_str[:63]} | {bit_str[63]}")
                st.metric("Total encoded bits", f"{len(trace.final_bits)}")

        except Exception as e:
            st.error(f"Encoding error: {e}")
            st.stop()

        # ── Step 2: Tile-based embedding ───────────────────────────────────
        st.subheader("Step 2 — Tile-based LSS optimisation")

        stego_algo = StegoSpreadSpectrumDINO(
            epsilon=epsilon,
            margin=margin,
            num_steps=1000,
            qualities=eot_qualities,
            bits_per_tile=64, # Fixed
            device=device,
        )

        orig_tensor = pil_to_tensor(orig_pil)

        tile_status_placeholder = st.empty()
        tile_statuses = ["wait"] * NUM_TILES
        tile_accs     = [None]  * NUM_TILES

        overall_bar    = st.progress(0.0)
        tile_info_text = st.empty()

        def render_tile_grid():
            cells = ""
            for i in range(NUM_TILES):
                label = f"T{i+1}"
                if tile_accs[i] is not None:
                    label += f"<br>{tile_accs[i]:.1f}%"
                cls = tile_statuses[i]
                cells += f'<div class="tile-cell {cls}">{label}</div>'
            return f'<div class="tile-grid">{cells}</div>'

        tile_status_placeholder.markdown(render_tile_grid(), unsafe_allow_html=True)

        def tile_callback(tile_idx, step, loss, embed_loss, acc):
            tile_statuses[tile_idx] = "active"
            tile_accs[tile_idx]     = acc
            progress_tiles_done = sum(1 for s in tile_statuses if s == "done")
            overall = (progress_tiles_done + (step + 1) / 1000) / NUM_TILES
            overall_bar.progress(min(overall, 1.0))
            tile_info_text.markdown(
                f"**Tile {tile_idx+1}/{NUM_TILES}** | "
                f"Step {step} | Loss {loss:.4f} | Margin {embed_loss:.5f} | Acc {acc:.2f}%"
            )
            tile_status_placeholder.markdown(render_tile_grid(), unsafe_allow_html=True)

        original_embed_tile = stego_algo._embed_tile

        def hooked_embed_tile(emb, orig_tile, bits, C_t, tile_idx, callback=None):
            result = original_embed_tile(emb, orig_tile, bits, C_t, tile_idx, callback)
            tile_statuses[tile_idx] = "done"
            tile_status_placeholder.markdown(render_tile_grid(), unsafe_allow_html=True)
            return result

        stego_algo._embed_tile = hooked_embed_tile

        accs, stego_tensor = stego_algo.embed_bits(
            embedder, orig_tensor, bit_tensor, callback=tile_callback
        )

        overall_bar.progress(1.0)
        mean_acc = sum(accs) / len(accs)
        st.success(f"✅ Embedding complete! Mean tile accuracy: **{mean_acc:.2f}%**")

        stego_pil = tensor_to_pil(stego_tensor)
        with col_img2:
            st.subheader("Stego image")
            st.image(stego_pil, use_container_width=True)

            buf = io.BytesIO()
            stego_pil.save(buf, format="PNG")
            st.download_button(
                "⬇️ Download stego image",
                data=buf.getvalue(),
                file_name="stego_dino_tile_bch.png",
                mime="image/png",
                use_container_width=True,
            )

        # ── Step 3: Robustness extraction ──────────────────────────────────
        st.subheader("Step 3 — Robustness & Extraction")

        for q in [100, 90, 75, 70, 60, 50]:
            with st.expander(f"JPEG quality {q}", expanded=(q in [90, 70, 60])):
                comp  = compress_jpeg(stego_tensor, quality=q)
                ext   = stego_algo.extract_bits(embedder, comp)

                total_correct = (ext == bit_tensor.int()).sum().item()
                total_acc     = total_correct / 1024 * 100

                ext_groups = ext.reshape(NUM_TILES, 64)
                bit_groups = bit_tensor.int().reshape(NUM_TILES, 64)
                per_tile_accs = [
                    (ext_groups[t] == bit_groups[t]).float().mean().item() * 100
                    for t in range(NUM_TILES)
                ]

                cols = st.columns(4)
                for t in range(NUM_TILES):
                    with cols[t % 4]:
                        colour = "🟢" if per_tile_accs[t] >= 90 else ("🟡" if per_tile_accs[t] >= 75 else "🔴")
                        st.markdown(f"{colour} **T{t+1}:** {per_tile_accs[t]:.1f}%")

                st.write(f"**Raw bit accuracy (all tiles):** {total_correct}/1024 = {total_acc:.2f}%")

                try:
                    decoded_text = PayloadDecoder.decode(
                        ext.tolist(),
                        encoding_name="cl100k_base",
                        bch_k=bch_k,
                        use_delta_zigzag=use_delta_zigzag,
                    )
                    st.success("**ECC (BCH):** ✅ SUCCESS")
                    st.info(f"**Decoded:** {decoded_text}")
                except Exception as e:
                    st.error(f"**ECC (BCH):** ❌ FAILED — {e}")

                # Always show the trace to help diagnose where it failed
                with st.expander(f"🔍 Decoding Pipeline Trace (Q={q})"):
                    trace_d = PayloadDecoder.decode_with_trace(ext.tolist(), encoding_name="cl100k_base", bch_k=bch_k, use_delta_zigzag=use_delta_zigzag)
                    
                    if trace_d.error_message:
                        st.error(f"**Decoding failed at stage:** {trace_d.failed_stage}")
                        st.error(f"**Error:** {trace_d.error_message}")
                    
                    st.markdown("**① BCH Decode** — 16 tiles × 63-bit codewords → message bits")
                    if trace_d.bch_decoded_msg_bits:
                        st.markdown(f"Total message bits recovered: **{len(trace_d.bch_decoded_msg_bits)}**")
                    else:
                        st.warning("BCH decoding did not complete or failed at the start.")
                    
                    if trace_d.compressed_bytes:
                        st.markdown("**② Brotli Decompress**")
                        st.code(trace_d.compressed_bytes.hex(), language="text")
                        if trace_d.decompressed_bytes:
                            st.success("Decompression successful!")
                            st.code(trace_d.decompressed_bytes.hex(), language="text")
                    
                    if trace_d.varint_values:
                        st.markdown("**③ Varint Decode** → ZigZag values" if use_delta_zigzag else "**③ Varint Decode** → Token IDs")
                        st.write(trace_d.varint_values)
                    
                    if use_delta_zigzag and trace_d.zigzag_decoded:
                        st.markdown("**④ ZigZag Decode** → Signed deltas")
                        st.write(trace_d.zigzag_decoded)
                    
                    if use_delta_zigzag and trace_d.delta_decoded:
                        st.markdown("**⑤ Delta Decode** → Token IDs")
                        st.write(trace_d.delta_decoded)
                    
                    if trace_d.recovered_text:
                        st.markdown("**⑥ Detokenize** → Text")
                        st.success(trace_d.recovered_text)
