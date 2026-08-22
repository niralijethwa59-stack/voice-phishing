from datasets import load_dataset, Audio
import soundfile as sf
import os
import io

OUTPUT = "dataset/fake"
TARGET_TOTAL = 100

os.makedirs(OUTPUT, exist_ok=True)

# Count existing WAV files
existing_files = [
    f for f in os.listdir(OUTPUT)
    if f.lower().endswith((".wav", ".mp3", ".flac", ".ogg"))
]

existing_count = len(existing_files)

print(f"Existing fake audio files: {existing_count}")

if existing_count >= TARGET_TOTAL:
    print("You already have 100 fake audio files.")
    exit()

needed = TARGET_TOTAL - existing_count

print(f"Need {needed} more fake audio files.")
print("Loading ASVspoof dataset...")

# Disable automatic audio decoding.
# This avoids the TorchCodec problem.
ds = load_dataset(
    "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA",
    split="test",
    streaming=True
)

ds = ds.cast_column("audio", Audio(decode=False))

count = 0

for item in ds:

    # 1 = spoof/fake
    if item["label"] == 1:

        audio = item["audio"]

        # Audio is returned as raw bytes
        audio_bytes = audio["bytes"]

        if audio_bytes is None:
            continue

        audio_data, sample_rate = sf.read(
            io.BytesIO(audio_bytes)
        )

        filename = f"asvspoof_fake_{existing_count + count + 1:03d}.wav"
        filepath = os.path.join(OUTPUT, filename)

        sf.write(
            filepath,
            audio_data,
            sample_rate
        )

        count += 1

        print(f"Saved {filename} ({count}/{needed})")

        if count >= needed:
            break

print()
print(f"Done! Added {count} fake audio files.")
print(f"Total fake audio files: {existing_count + count}")