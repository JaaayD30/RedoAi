# main.py

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
import json
import time
import numpy as np
import faiss
from PIL import Image
from torchvision import transforms
import io
import base64
import asyncio
import os
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Dict, Any

# --- 1. Global Paths & Device ---
# CRITICAL FIXES: Paths updated to use ../../ and ./ for your current location (app/backend)
CYCLEGAN_PATH = '../../weights/cyclegan_checkpoint_250.pth'
PIX2PIX_GENERATOR_PATH = '../../weights/generator_model.pth'
RAG_DATA_PATH = './data/minimalist_logo_principles.json'

# Use GPU if available (recommended for performance), otherwise CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 256

# Global Model Variables (will be loaded on startup)
G_CycleGAN = None
G_Pix2pix = None
llm_tokenizer = None
llm_model = None
embedder = None
rag_index = None
rag_principles = None


# --- 2. GAN ARCHITECTURES (A6, A7) ---

class CycleGANGenerator(nn.Module):
    def __init__(self, channels=3, num_residual_blocks=6):
        super(CycleGANGenerator, self).__init__();
        def residual_block(channels):
            return nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1, padding_mode='reflect'), nn.InstanceNorm2d(channels), nn.ReLU(inplace=True), nn.Conv2d(channels, channels, 3, 1, 1, padding_mode='reflect'), nn.InstanceNorm2d(channels))
        self.main = nn.Sequential(
            nn.Conv2d(3, 64, 7, 1, 3, padding_mode='reflect'), nn.InstanceNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1), nn.InstanceNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, 2, 1), nn.InstanceNorm2d(256), nn.ReLU(inplace=True),
            *[residual_block(256) for _ in range(num_residual_blocks)],
            nn.ConvTranspose2d(256, 128, 3, 2, 1, output_padding=1), nn.InstanceNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 3, 2, 1, output_padding=1), nn.InstanceNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, 7, 1, 3, padding_mode='reflect'), nn.Tanh()
        )
    def forward(self, x): return self.main(x)

class Downsample(nn.Module):
    def __init__(self, filters_in, filters_out, apply_batchnorm=True):
        super(Downsample, self).__init__(); self.apply_batchnorm = apply_batchnorm; self.conv = nn.Conv2d(filters_in, filters_out, kernel_size=4, stride=2, padding=1, bias=False)
        if self.apply_batchnorm: self.batchnorm = nn.BatchNorm2d(filters_out)
        self.leaky_relu = nn.LeakyReLU(0.2)
    def forward(self, x):
        x = self.conv(x);
        if self.apply_batchnorm: x = self.batchnorm(x);
        return self.leaky_relu(x)

class Upsample(nn.Module):
    def __init__(self, filters_in, filters_out, apply_dropout=False):
        super(Upsample, self).__init__(); self.apply_dropout = apply_dropout; self.conv_transpose = nn.ConvTranspose2d(filters_in, filters_out, kernel_size=4, stride=2, padding=1, bias=False)
        self.batchnorm = nn.BatchNorm2d(filters_out);
        if self.apply_dropout: self.dropout = nn.Dropout(0.5);
        self.relu = nn.ReLU()
    def forward(self, x):
        x = self.conv_transpose(x); x = self.batchnorm(x);
        if self.apply_dropout: x = self.dropout(x);
        return self.relu(x)

class Pix2pixGenerator(nn.Module):
    def __init__(self, output_channels=3):
        super(Pix2pixGenerator, self).__init__();
        self.down1 = Downsample(3, 64, apply_batchnorm=False); self.down2 = Downsample(64, 128); self.down3 = Downsample(128, 256)
        self.down4 = Downsample(256, 512); self.down5 = Downsample(512, 512); self.down6 = Downsample(512, 512)
        self.down7 = Downsample(512, 512); self.down8 = Downsample(512, 512)

        self.up1 = Upsample(512, 512, apply_dropout=True); self.up2 = Upsample(1024, 512, apply_dropout=True)
        self.up3 = Upsample(1024, 512, apply_dropout=True); self.up4 = Upsample(1024, 512)
        self.up5 = Upsample(1024, 256); self.up6 = Upsample(512, 128); self.up7 = Upsample(256, 64)

        self.last = nn.ConvTranspose2d(128, output_channels, kernel_size=4, stride=2, padding=1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        d1 = self.down1(x); d2 = self.down2(d1); d3 = self.down3(d2); d4 = self.down4(d3); d5 = self.down5(d4); d6 = self.down6(d5); d7 = self.down7(d6); d8 = self.down8(d7)
        u1 = self.up1(d8); u1 = torch.cat([u1, d7], dim=1); u2 = self.up2(u1); u2 = torch.cat([u2, d6], dim=1); u3 = self.up3(u2); u3 = torch.cat([u3, d5], dim=1); u4 = self.up4(u3); u4 = torch.cat([u4, d4], dim=1)
        u5 = self.up5(u4); u5 = torch.cat([u5, d3], dim=1); u6 = self.up6(u5); u6 = torch.cat([u6, d2], dim=1); u7 = self.up7(u6); u7 = torch.cat([u7, d1], dim=1)
        x = self.last(u7); x = self.tanh(x)
        return x

# --- 3. MODEL AND RAG UTILITIES ---

def load_generator_weights(model_type, path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Weight file not found at: {path}")
        
    if model_type == 'cyclegan':
        model = CycleGANGenerator().to(device); checkpoint = torch.load(path, map_location=device); 
        model.load_state_dict(checkpoint['G_A2B'], strict=False);
    elif model_type == 'pix2pix':
        model = Pix2pixGenerator().to(device); state_dict = torch.load(path, map_location=device)
        model.load_state_dict(state_dict, strict=False); 
    model.eval(); return model

def retrieve_context(user_query, top_k=5):
    """A2: RAG Retrieval (FAISS search)"""
    if embedder is None or rag_index is None:
        raise RuntimeError("RAG components not initialized.")
        
    query_embedding = embedder.encode([user_query])
    distances, indices = rag_index.search(query_embedding, top_k)
    return [rag_principles[i] for i in indices[0]]

def run_rag_llm(instruction, design_brief):
    """A2: DeepSeek LLM Refinement - Generates refined prompt."""
    if llm_model is None or llm_tokenizer is None:
        raise RuntimeError("LLM not initialized.")
        
    retrieved = retrieve_context(instruction)
    refinement_prompt = f"""
    User Instruction: {instruction}
    Design Brief: {design_brief}
    Relevant Design Principles:
    {chr(10).join(retrieved)}

    Now refine this into a professional, creative prompt for a logo generator:
    """

    current_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if current_device.type == 'cuda':
        llm_model.to(current_device)
        inputs = llm_tokenizer(refinement_prompt, return_tensors="pt").to(current_device)
    else:
        inputs = llm_tokenizer(refinement_prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = llm_model.generate(**inputs, max_new_tokens=150, temperature=0.7, do_sample=True, pad_token_id=llm_tokenizer.eos_token_id)

    refined_text = llm_tokenizer.decode(outputs[0], skip_special_tokens=True)

    if current_device.type == 'cuda':
        llm_model.cpu() 
        torch.cuda.empty_cache() 

    return refined_text, retrieved

def get_style_vector(refined_text):
    """A3: LLM Output Conversion to Style Vector (BERT proxy)"""
    if embedder is None:
        raise RuntimeError("Embedder not initialized.")
        
    return embedder.encode([refined_text])[0]


# --- 4. FASTAPI APP SETUP ---

app = FastAPI()

# CORS Middleware (Allows your Next.js frontend on 3000 to talk to the backend on 8000)
origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model Loading on Startup Event
@app.on_event("startup")
def load_all_models():
    global G_CycleGAN, G_Pix2pix, llm_tokenizer, llm_model, embedder, rag_index, rag_principles

    print("--- Starting Model Load ---")
    try:
        # Load GAN Models
        G_CycleGAN = load_generator_weights('cyclegan', CYCLEGAN_PATH)
        G_Pix2pix = load_generator_weights('pix2pix', PIX2PIX_GENERATOR_PATH)
        print("✅ GAN Models loaded.")

        # Load RAG/LLM Components
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        llm_tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-llm-7b-chat")
        
        # FIX: Load LLM efficiently, forcing offload to CPU/System RAM
        llm_model = AutoModelForCausalLM.from_pretrained(
            "deepseek-ai/deepseek-llm-7b-chat",
            device_map={"": "cpu"}, # CRITICAL FIX for 16GB RAM machines
            torch_dtype=torch.float32,
            load_in_4bit=True
        ).eval()

        # RAG Data and FAISS Index
        with open(RAG_DATA_PATH, "r") as f:
            rag_data = json.load(f)
        rag_principles = rag_data["categories"][0]["principles"]
        rag_embeddings = embedder.encode(rag_principles)
        rag_index = faiss.IndexFlatL2(rag_embeddings.shape[1])
        rag_index.add(np.array(rag_embeddings))

        print("✅ RAG/LLM resources loaded.")
    except Exception as e:
        print(f"❌ FATAL: Model or resource loading failed: {e}. Check file paths and hardware/VRAM requirements.")


# --- 5. ENDPOINTS ---

@app.post("/api/copyright-check")
async def check_copyright(image: UploadFile = File(...)):
    """Handles image upload and performs a placeholder copyright check (A4)."""
    
    # NOTE: IMPLEMENT YOUR ACTUAL A4 LOGIC HERE. This is currently a placeholder.
    
    try:
        await image.read()
    except Exception as e:
        return JSONResponse(status_code=500, content={"detected": False, "message": f"Error reading image: {e}"})

    # Placeholder result matching your frontend's expected response structure
    is_detected = False
    matched_logo = None
    similarity = 0.0

    if is_detected:
        return {
            "detected": True,
            "matchedLogo": matched_logo,
            "similarity": similarity
        }
    else:
        return {"detected": False}


# --- Streaming Helper ---
def send_sse(data: Dict[str, Any]):
    """Formats data into Server-Sent Events (SSE) format."""
    return f"data: {json.dumps(data)}\n\n"

# --- Streaming Pipeline ---
async def ai_processing_pipeline(image_bytes: bytes, inputs: Dict[str, str]):
    """Runs the full A1 -> A7 ML pipeline with progress streaming."""
    
    if not all([G_CycleGAN, G_Pix2pix, llm_model, rag_index]):
        yield send_sse({"type": "error", "message": "ML components failed to load on startup."})
        return
    
    iteration = int(inputs['iteration'])
    
    # Steps 1-6 are the pipeline logic, yielding progress updates
    yield send_sse({"type": "progress", "pipeline": "Setup", "step": "Loading Image and Inputs", "progress": 5})
    await asyncio.sleep(0.1)
    
    try:
        # A1: Image Preprocessing
        input_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        logo_tensor = transforms.Compose([
            transforms.Resize(IMG_SIZE), transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(), transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])(input_image).unsqueeze(0).to(device)
    except Exception as e:
        yield send_sse({"type": "error", "message": f"Image loading failed: {e}"})
        return
    
    yield send_sse({"type": "progress", "pipeline": "Setup", "step": "Image Preprocessed", "progress": 10})

    # A2 & A3: RAG + LLM (FIXED)
    yield send_sse({"type": "progress", "pipeline": "Prompt Refinement", "step": "Running RAG Context Retrieval (A2)", "progress": 20})
    try:
        # FIX 1: Run LLM in a separate thread to prevent blocking the event loop
        refined_prompt, _ = await asyncio.to_thread(
            run_rag_llm, 
            inputs['prompt'], 
            inputs['designBrief']
        )
        # NOTE: get_style_vector is fast enough to run synchronously
        get_style_vector(refined_prompt) 
    except Exception as e:
        yield send_sse({"type": "error", "message": f"LLM/RAG processing failed: {e}"})
        return
    
    yield send_sse({"type": "progress", "pipeline": "Prompt Refinement", "step": "Prompt Vector Generated (A3)", "progress": 30})

    # A6: CycleGAN (Initial Revision) (FIXED)
    yield send_sse({"type": "progress", "pipeline": "Initial Revision", "step": "Running CycleGAN Translation (A6)", "progress": 40})
    G_CycleGAN.to(device)
    try:
        # FIX 2: Run CycleGAN in a separate thread
        with torch.no_grad():
            a6_output = await asyncio.to_thread(G_CycleGAN, logo_tensor)
    except Exception as e:
        yield send_sse({"type": "error", "message": f"CycleGAN (A6) failed: {e}"})
        return
    yield send_sse({"type": "progress", "pipeline": "Initial Revision", "step": "A6 Output Generated", "progress": 60})
    
    # A7: Pix2pix (Final Refinement) (FIXED)
    yield send_sse({"type": "progress", "pipeline": "Final Refinement", "step": "Running Pix2pix Refinement (A7)", "progress": 70})
    G_Pix2pix.to(device)
    try:
        # FIX 3: Run Pix2pix in a separate thread
        with torch.no_grad():
            a7_output = await asyncio.to_thread(G_Pix2pix, a6_output)
    except Exception as e:
        yield send_sse({"type": "error", "message": f"Pix2pix (A7) failed: {e}"})
        return
        
    yield send_sse({"type": "progress", "pipeline": "Final Refinement", "step": "Image Synthesis Complete", "progress": 90})

    # Final Output Processing (Base64 Encoding)
    output_image_pil = transforms.ToPILImage()(a7_output.squeeze(0) * 0.5 + 0.5) 
    buffered = io.BytesIO()
    output_image_pil.save(buffered, format="PNG")
    revised_image_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    torch.cuda.empty_cache()

    # Yield Completion
    final_result = {
        "type": "complete",
        "imageUrl": f"data:image/png;base64,{revised_image_base64}", 
        "iteration": iteration,
        "enhancedPrompt": refined_prompt,
    }
    yield send_sse(final_result)
    
    
@app.post("/api/process")
async def process_inputs(
    image: UploadFile = File(...),
    designBrief: str = Form(...),
    prompt: str = Form(...),
    iteration: str = Form(...),
    previousImage: str = Form(""),
):
    """Next.js /api/process endpoint that initiates the streaming pipeline."""
    
    image_bytes = await image.read()
    
    inputs = {
        "designBrief": designBrief,
        "prompt": prompt,
        "iteration": iteration,
        "previousImage": previousImage
    }

    return StreamingResponse(
        ai_processing_pipeline(image_bytes, inputs),
        media_type="text/event-stream"
    )