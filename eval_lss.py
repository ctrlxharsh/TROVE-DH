import os
import io
import torch
import torchvision.transforms as T
from PIL import Image
import pandas as pd
import plotly.express as px
from glob import glob

from src.models.embedder import CLIPResNetEmbedder
from src.steganography.lss import StegoSpreadSpectrumCLIP
from src.utils import load_1024_image, bytes_to_bits, bits_to_bytes
from src.payload import PayloadEncoder, PayloadDecoder

import warnings
warnings.filterwarnings("ignore")

def tensor_to_pil(tensor):
    return T.ToPILImage()(tensor.squeeze(0).cpu())

def pil_to_tensor(pil_img, device):
    return T.ToTensor()(pil_img).unsqueeze(0).to(device)

def compress_jpeg(tensor, quality=100, device="cuda"):
    pil_img = tensor_to_pil(tensor)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, subsampling=0)
    buf.seek(0)
    compressed_pil = Image.open(buf).convert("RGB")
    return pil_to_tensor(compressed_pil, device)

def evaluate_stego_robustness():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Setting up environment on {device}")
    
    embedder = CLIPResNetEmbedder(device=device)
    # Instantiate the new Latent Spread-Spectrum approach with Expectation Over Transformation
    stego_algo = StegoSpreadSpectrumCLIP(epsilon=0.2, margin=0.2, num_steps=400, qualities=[50, 70, 90], device=device)

    test_img_dir = "/teamspace/studios/this_studio/test-img/processed_1024"
    extensions = ["*.png", "*.jpg", "*.jpeg"]
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob(os.path.join(test_img_dir, ext)))
    
    image_paths = image_paths[:3]
    if not image_paths:
        print("No images found in", test_img_dir)
        return
        
    qualities = [100, 95, 90, 85, 80, 75, 70, 60, 50, 40]
    results = []

    print(f"Found {len(image_paths)} images for evaluation. Testing Qualities: {qualities}")

    for idx, img_path in enumerate(image_paths):
        img_name = os.path.basename(img_path)
        print(f"\n--- Testing Image {idx+1}/{len(image_paths)}: {img_name} ---")
        
        orig_tensor = load_1024_image(img_path, device)
        
        # TEST 1: RAW BITS
        print("  -> Subtest 1: Embedding 512 Raw Random Bits via LSS...")
        torch.manual_seed(42 + idx)
        raw_bits = torch.randint(0, 2, (512,), device=device, dtype=torch.float32)
        
        best_acc, adv_raw_tensor = stego_algo.embed_bits(embedder, orig_tensor, raw_bits)
        print(f"     [Raw Embedded] Baseline zero-compression bit accuracy: {best_acc:.2f}%")
        
        for q in qualities:
            comp_tensor = compress_jpeg(adv_raw_tensor, quality=q, device=device)
            extracted = stego_algo.extract_bits(embedder, comp_tensor)
            bit_acc = (extracted == raw_bits).float().mean().item() * 100.0
            
            results.append({
                "Image": img_name,
                "Test_Type": "Raw Bits (LSS)",
                "Quality": q,
                "Bit_Accuracy": bit_acc,
                "Decoded": None
            })

        # TEST 2: TOKEN PIPELINE
        print("  -> Subtest 2: Embedding Token Pipeline Bits via LSS...")
        secret_text = "Short text for robust error correction test!"
        encoded = PayloadEncoder.encode(secret_text, encoding_name="cl100k_base", total_bits=512, bch_k=30, brotli_quality=11)
        bit_list = bytes_to_bits(encoded.packets[0].bch_encoded_bits)
        
        if len(bit_list) < 512:
            bit_list.extend([0] * (512 - len(bit_list)))
        elif len(bit_list) > 512:
            bit_list = bit_list[:512]
            
        token_bits = torch.tensor(bit_list, dtype=torch.float32, device=device)
        best_acc_tok, adv_tok_tensor = stego_algo.embed_bits(embedder, orig_tensor, token_bits)
        print(f"     [Token Embedded] Baseline zero-compression bit accuracy: {best_acc_tok:.2f}%")
        
        for q in qualities:
            comp_tensor = compress_jpeg(adv_tok_tensor, quality=q, device=device)
            extracted = stego_algo.extract_bits(embedder, comp_tensor)
            bit_acc = (extracted == token_bits).float().mean().item() * 100.0
            
            extracted_bytes = bits_to_bytes(extracted)
            decode_success = False
            try:
                decoded_text = PayloadDecoder.decode(extracted_bytes, encoding_name="cl100k_base", bch_k=30)
                if secret_text in decoded_text or decoded_text == secret_text:
                    decode_success = True
            except Exception:
                pass
                
            results.append({
                "Image": img_name,
                "Test_Type": "Token Pipeline (LSS)",
                "Quality": q,
                "Bit_Accuracy": bit_acc,
                "Decoded": decode_success
            })
            if decode_success:
                print(f"     Q={q:3d} | Acc={bit_acc:6.2f}% | Decoded: SUCCESS")
            else:
                print(f"     Q={q:3d} | Acc={bit_acc:6.2f}% | Decoded: FAILED")

    df = pd.DataFrame(results)
    out_dir = "/teamspace/studios/this_studio/LSS_Stego/charts"
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "jpeg_eval_results_512_lss.csv"), index=False)
    
    df_agg = df.groupby(["Quality", "Test_Type"])["Bit_Accuracy"].mean().reset_index()
    fig = px.line(df_agg, x="Quality", y="Bit_Accuracy", color="Test_Type", 
                  markers=True, title="LSS Approach: Average Bit Accuracy vs. JPEG Quality (512 Bits)")
    fig.update_xaxes(autorange="reversed") 
    fig.update_layout(yaxis_range=[50, 105], yaxis_title="Bit Accuracy (%)", xaxis_title="JPEG Quality")
    fig.write_html(os.path.join(out_dir, "bit_acc_vs_quality_512_lss.html"))
    fig.write_image(os.path.join(out_dir, "bit_acc_vs_quality_512_lss.png"))

    df_tok = df[df["Test_Type"] == "Token Pipeline (LSS)"]
    df_tok_agg = df_tok.groupby("Quality")["Decoded"].mean().reset_index()
    df_tok_agg["Decoded"] = df_tok_agg["Decoded"] * 100 
    
    fig2 = px.bar(df_tok_agg, x="Quality", y="Decoded", 
                  title="LSS Approach: Token Recovery Success Rate vs. JPEG Quality",
                  text_auto='.0f')
    fig2.update_xaxes(autorange="reversed", type="category")
    fig2.update_layout(yaxis_range=[0, 110], yaxis_title="Success Rate (%)", xaxis_title="JPEG Quality")
    fig2.write_html(os.path.join(out_dir, "decode_success_vs_quality_512_lss.html"))
    fig2.write_image(os.path.join(out_dir, "decode_success_vs_quality_512_lss.png"))

    print(f"\nEvaluation Complete! Results and interactive charts saved to {out_dir}")

if __name__ == "__main__":
    evaluate_stego_robustness()
