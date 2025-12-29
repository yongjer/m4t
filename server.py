"""
Real-time Speech-to-Text Translation Server
Japanese → Traditional Chinese using SeamlessM4T v2 Large
"""

import asyncio
import json
import logging
from typing import Optional

import numpy as np
import torch
import torchaudio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
MODEL_NAME = "facebook/seamless-m4t-v2-large"
SOURCE_LANG = "jpn"  # Japanese
TARGET_LANG = "cmn_Hant"  # Traditional Chinese
SAMPLE_RATE = 16000  # Model expects 16kHz audio

app = FastAPI(title="SeamlessM4T S2TT Server")

# Global model and processor (loaded once at startup)
model: Optional[SeamlessM4Tv2ForSpeechToText] = None
processor: Optional[AutoProcessor] = None
device: Optional[torch.device] = None


@app.on_event("startup")
async def load_model():
    """Load the SeamlessM4T model on server startup."""
    global model, processor, device
    
    logger.info(f"Loading model: {MODEL_NAME}")
    logger.info("This may take a few minutes...")
    
    # Determine device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        logger.warning("CUDA not available, using CPU (will be slow)")
    
    # Load processor and model
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(MODEL_NAME)
    model = model.to(device)
    model.eval()
    
    logger.info("Model loaded successfully!")


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "model": MODEL_NAME,
        "source_lang": SOURCE_LANG,
        "target_lang": TARGET_LANG,
    }


@app.get("/health")
async def health():
    """Health check for model status."""
    return {
        "model_loaded": model is not None,
        "device": str(device) if device else None,
    }


def translate_audio(audio_array: np.ndarray, sample_rate: int) -> str:
    """
    Translate audio from Japanese to Traditional Chinese.
    
    Args:
        audio_array: Audio waveform as numpy array
        sample_rate: Sample rate of the audio
        
    Returns:
        Translated text in Traditional Chinese
    """
    global model, processor, device
    
    if model is None or processor is None:
        raise RuntimeError("Model not loaded")
    
    # Convert to tensor
    audio_tensor = torch.from_numpy(audio_array).float()
    
    # Ensure mono audio
    if audio_tensor.dim() == 2:
        audio_tensor = audio_tensor.mean(dim=0)
    
    # Resample to 16kHz if necessary
    if sample_rate != SAMPLE_RATE:
        audio_tensor = torchaudio.functional.resample(
            audio_tensor.unsqueeze(0), 
            orig_freq=sample_rate, 
            new_freq=SAMPLE_RATE
        ).squeeze(0)
    
    # Process audio
    audio_inputs = processor(
        audios=audio_tensor.numpy(),
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    )
    
    # Move to device
    audio_inputs = {k: v.to(device) for k, v in audio_inputs.items()}
    
    # Generate translation (text only, no speech)
    with torch.no_grad():
        output_tokens = model.generate(
            **audio_inputs,
            tgt_lang=TARGET_LANG,
            generate_speech=False
        )
    
    # Decode the output
    translated_text = processor.decode(
        output_tokens[0].tolist()[0],
        skip_special_tokens=True
    )
    
    return translated_text


@app.websocket("/ws/translate")
async def websocket_translate(websocket: WebSocket):
    """
    WebSocket endpoint for real-time audio translation.
    
    Protocol:
    - Client sends JSON: {"audio": <base64 or list of floats>, "sample_rate": 16000}
    - Server responds JSON: {"text": "translated text", "status": "ok"}
    """
    await websocket.accept()
    logger.info("Client connected")
    
    try:
        while True:
            # Receive audio data
            data = await websocket.receive_text()
            message = json.loads(data)
            
            # Parse audio data
            audio_data = message.get("audio", [])
            sample_rate = message.get("sample_rate", SAMPLE_RATE)
            
            if not audio_data:
                await websocket.send_json({
                    "status": "error",
                    "message": "No audio data received"
                })
                continue
            
            # Convert to numpy array
            audio_array = np.array(audio_data, dtype=np.float32)
            
            # Check if audio is too short
            min_samples = int(0.5 * SAMPLE_RATE)  # Minimum 0.5 seconds
            if len(audio_array) < min_samples:
                await websocket.send_json({
                    "status": "error",
                    "message": "Audio too short (minimum 0.5 seconds)"
                })
                continue
            
            try:
                # Perform translation
                translated_text = translate_audio(audio_array, sample_rate)
                
                await websocket.send_json({
                    "status": "ok",
                    "text": translated_text,
                    "source_lang": SOURCE_LANG,
                    "target_lang": TARGET_LANG,
                })
                
                logger.info(f"Translated: {translated_text[:50]}...")
                
            except Exception as e:
                logger.error(f"Translation error: {e}")
                await websocket.send_json({
                    "status": "error",
                    "message": str(e)
                })
                
    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
