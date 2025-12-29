"""
Real-time Speech-to-Text Translation Client
Captures Japanese speech and displays Traditional Chinese translation
"""

import argparse
import asyncio
import json
import queue
import sys
import threading
from typing import Optional

import numpy as np
import sounddevice as sd

try:
    import websockets
except ImportError:
    print("Please install websockets: pip install websockets")
    sys.exit(1)

# Configuration
DEFAULT_SERVER = "ws://localhost:8000/ws/translate"
SAMPLE_RATE = 16000  # Hz
CHANNELS = 1  # Mono
CHUNK_DURATION = 3.0  # Seconds of audio to send at a time
SILENCE_THRESHOLD = 0.01  # RMS threshold for silence detection
MIN_SPEECH_DURATION = 0.5  # Minimum seconds of speech before sending


class AudioCapture:
    """Handles microphone audio capture with voice activity detection."""
    
    def __init__(self, sample_rate: int = SAMPLE_RATE, chunk_duration: float = CHUNK_DURATION):
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.audio_queue: queue.Queue = queue.Queue()
        self.is_recording = False
        self.stream: Optional[sd.InputStream] = None
        
        # Buffer for accumulating audio
        self.buffer: list = []
        self.speech_detected = False
        self.silence_frames = 0
        
    def _audio_callback(self, indata, frames, time, status):
        """Callback for audio stream."""
        if status:
            print(f"Audio status: {status}", file=sys.stderr)
        
        # Calculate RMS for voice activity detection
        rms = np.sqrt(np.mean(indata ** 2))
        
        if rms > SILENCE_THRESHOLD:
            self.speech_detected = True
            self.silence_frames = 0
            self.buffer.extend(indata[:, 0].tolist())
        elif self.speech_detected:
            self.silence_frames += 1
            self.buffer.extend(indata[:, 0].tolist())
            
            # After ~0.5 seconds of silence, send the buffered audio
            silence_threshold_frames = int(0.5 * self.sample_rate / frames)
            if self.silence_frames > silence_threshold_frames:
                if len(self.buffer) >= int(MIN_SPEECH_DURATION * self.sample_rate):
                    self.audio_queue.put(self.buffer.copy())
                self.buffer.clear()
                self.speech_detected = False
                self.silence_frames = 0
    
    def start(self):
        """Start audio capture."""
        self.is_recording = True
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=CHANNELS,
            dtype=np.float32,
            callback=self._audio_callback,
            blocksize=int(self.sample_rate * 0.1)  # 100ms blocks
        )
        self.stream.start()
        print(f"🎤 Recording... (Speak Japanese, press Ctrl+C to stop)")
        print(f"   Sample rate: {self.sample_rate} Hz")
        print("-" * 50)
    
    def stop(self):
        """Stop audio capture."""
        self.is_recording = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
    
    def get_audio(self, timeout: float = 0.1) -> Optional[list]:
        """Get audio chunk from queue."""
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None


async def translation_client(server_url: str):
    """
    Connect to the translation server and stream audio for translation.
    """
    audio_capture = AudioCapture()
    
    print(f"Connecting to server: {server_url}")
    
    try:
        async with websockets.connect(server_url) as websocket:
            print("✓ Connected to server")
            print()
            
            # Start audio capture
            audio_capture.start()
            
            try:
                while True:
                    # Get audio from queue
                    audio_data = audio_capture.get_audio(timeout=0.1)
                    
                    if audio_data:
                        # Send audio to server
                        message = {
                            "audio": audio_data,
                            "sample_rate": SAMPLE_RATE
                        }
                        await websocket.send(json.dumps(message))
                        
                        # Wait for response
                        response = await websocket.recv()
                        result = json.loads(response)
                        
                        if result.get("status") == "ok":
                            text = result.get("text", "")
                            if text.strip():
                                print(f"🇨🇳 {text}")
                        else:
                            error = result.get("message", "Unknown error")
                            print(f"⚠️  Error: {error}", file=sys.stderr)
                    
                    # Small delay to prevent CPU spinning
                    await asyncio.sleep(0.01)
                    
            except KeyboardInterrupt:
                print("\n\nStopping...")
            finally:
                audio_capture.stop()
                
    except ConnectionRefusedError:
        print(f"❌ Could not connect to server at {server_url}")
        print("   Make sure the server is running: python server.py")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


def list_audio_devices():
    """List available audio input devices."""
    print("Available audio input devices:")
    print("-" * 50)
    devices = sd.query_devices()
    for i, device in enumerate(devices):
        if device['max_input_channels'] > 0:
            marker = " (default)" if i == sd.default.device[0] else ""
            print(f"  [{i}] {device['name']}{marker}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Real-time Japanese to Traditional Chinese speech translation client"
    )
    parser.add_argument(
        "--server", "-s",
        default=DEFAULT_SERVER,
        help=f"WebSocket server URL (default: {DEFAULT_SERVER})"
    )
    parser.add_argument(
        "--list-devices", "-l",
        action="store_true",
        help="List available audio input devices"
    )
    parser.add_argument(
        "--device", "-d",
        type=int,
        default=None,
        help="Audio input device index (use --list-devices to see options)"
    )
    
    args = parser.parse_args()
    
    if args.list_devices:
        list_audio_devices()
        return
    
    if args.device is not None:
        sd.default.device[0] = args.device
    
    print("=" * 50)
    print("  Japanese → Traditional Chinese Translator")
    print("  Using SeamlessM4T v2 Large")
    print("=" * 50)
    print()
    
    # Run the async client
    asyncio.run(translation_client(args.server))


if __name__ == "__main__":
    main()
