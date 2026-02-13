import torch
import torchaudio
from pathlib import Path
from df.enhance import enhance, init_df
from df.io import load_audio, save_audio
from config import INPUT_DIR, OUTPUT_DIR, SAMPLE_RATE

# Initialize DeepFilterNet model (Loads the pre-trained model)
model, df_state, _ = init_df()

def process_file(input_path: Path, output_path: Path):
    """
    Loads, cleans, and saves a single audio file.
    """
    # 1. Load audio and resample to 48kHz
    # load_audio returns a PyTorch Tensor of shape [Channels, Samples]
    audio, sr = load_audio(str(input_path), sr=SAMPLE_RATE)

    # 2. CONVERT STEREO TO MONO (The Fix)
    # If audio has 2 channels [2, N], average them to 1 channel [1, N]
    # We use keepdim=True so it doesn't collapse into a 1D array [N]
    if audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)
    
    # 3. SAFETY CHECK: Ensure it is 2D [1, Samples]
    # DeepFilterNet WILL fail if it receives a 1D array
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)

    # 4. ENHANCE AUDIO
    # This removes the background noise
    enhanced = enhance(model, df_state, audio)

    # 5. SAVE OUTPUT
    # Save as a high-quality WAV file
    save_audio(str(output_path), enhanced, sr=SAMPLE_RATE)

def process_all_files():
    """
    Loops through the input directory and processes everything.
    """
    # Create output folder if it doesn't exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Get all files in the input folder
    audio_files = list(INPUT_DIR.glob("*.*"))
    
    if not audio_files:
        print(f"❌ No audio files found in: {INPUT_DIR}")
        return

    print(f"🚀 Found {len(audio_files)} files. Starting processing...")

    for audio_file in audio_files:
        # Define output filename (forcing .wav extension)
        out_file = OUTPUT_DIR / (audio_file.stem + "_cleaned.wav")
        
        print(f"🔊 Processing: {audio_file.name}...")
        try:
            process_file(audio_file, out_file)
            print(f"✅ Saved to: {out_file.name}")
        except Exception as e:
            print(f"❌ Failed to process {audio_file.name}: {e}")

    print("\n🎉 All files processed successfully!")

if __name__ == "__main__":
    process_all_files()