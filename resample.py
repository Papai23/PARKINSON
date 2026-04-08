"""
=============================================================================
 WAV File Resampler — Converts any WAV file to 22050 Hz
=============================================================================
 Usage:
   # Resample a specific file:
   python resample.py --input your_voice.wav

   # Resample and give it a custom output name:
   python resample.py --input your_voice.wav --output resampled_voice.wav

   # Resample ALL wav files in a folder:
   python resample.py --folder HC_AH

   # Resample ALL wav files in HC_AH and PD_AH folders at once:
   python resample.py --folder HC_AH --folder PD_AH
=============================================================================
"""

import os
import argparse
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

TARGET_SR = 22050   # target sample rate


def resample_wav(input_path: str, output_path: str = None,
                 target_sr: int = TARGET_SR) -> str:
    """
    Resample a single WAV file to target_sr Hz.
    Returns the output file path.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File not found: '{input_path}'")

    orig_sr, data = wavfile.read(input_path)

    if orig_sr == target_sr:
        print(f"  [=] '{os.path.basename(input_path)}' "
              f"already at {target_sr} Hz — skipped")
        return input_path

    # Stereo → mono
    if data.ndim == 2:
        data = data.mean(axis=1).astype(data.dtype)

    # Resample
    g    = gcd(target_sr, orig_sr)
    up   = target_sr // g
    down = orig_sr   // g

    resampled = resample_poly(data.astype(np.float64), up, down)
    resampled = np.clip(resampled, -32768, 32767).astype(np.int16)

    # Build output path if not given
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_resampled{ext}"

    wavfile.write(output_path, target_sr, resampled)
    print(f"  [+] '{os.path.basename(input_path)}' "
          f"({orig_sr} Hz) → '{os.path.basename(output_path)}' "
          f"({target_sr} Hz)")
    return output_path


def resample_folder(folder_path: str, target_sr: int = TARGET_SR):
    """
    Resample ALL WAV files in a folder IN-PLACE (overwrites originals).
    """
    if not os.path.exists(folder_path):
        print(f"  [!] Folder not found: '{folder_path}'")
        return

    wav_files = [f for f in os.listdir(folder_path)
                 if f.lower().endswith(".wav")]

    if not wav_files:
        print(f"  [!] No WAV files found in '{folder_path}'")
        return

    print(f"\n[+] Resampling {len(wav_files)} files in '{folder_path}' …")
    done = 0
    for fname in sorted(wav_files):
        fpath = os.path.join(folder_path, fname)
        try:
            orig_sr, _ = wavfile.read(fpath)
            if orig_sr == target_sr:
                print(f"  [=] '{fname}' already {target_sr} Hz — skipped")
                continue
            # Overwrite in-place
            resample_wav(fpath, output_path=fpath, target_sr=target_sr)
            done += 1
        except Exception as e:
            print(f"  [!] Failed '{fname}': {e}")

    print(f"[+] Done — {done} files resampled in '{folder_path}'")


def main():
    parser = argparse.ArgumentParser(
        description="Resample WAV files to 22050 Hz for Parkinson's detection",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--input",  metavar="WAV",
                        help="Single WAV file to resample")
    parser.add_argument("--output", metavar="WAV",
                        help="Output file name (optional, default: adds _resampled)")
    parser.add_argument("--folder", metavar="DIR", action="append",
                        help="Folder of WAV files to resample (can use multiple times)")
    parser.add_argument("--sr",     type=int, default=TARGET_SR,
                        help=f"Target sample rate (default: {TARGET_SR})")

    args = parser.parse_args()

    if not args.input and not args.folder:
        parser.print_help()
        print("\n── Quick Examples ──────────────────────────────────────")
        print("  python resample.py --input new_voice.wav")
        print("  python resample.py --input new_voice.wav --output voice_22k.wav")
        print("  python resample.py --folder HC_AH")
        print("  python resample.py --folder HC_AH --folder PD_AH")
        return

    # Single file
    if args.input:
        print(f"\n[+] Resampling '{args.input}' → {args.sr} Hz …")
        out = resample_wav(args.input, output_path=args.output,
                           target_sr=args.sr)
        print(f"\n[✓] Done! Resampled file: '{out}'")
        print(f"\n    Now run:")
        print(f"    python combined_pipeline.py --predict \"{out}\"")

    # Folder(s)
    if args.folder:
        for folder in args.folder:
            resample_folder(folder, target_sr=args.sr)
        print(f"\n[✓] All folders resampled!")
        print(f"\n    Now run:")
        print(f"    python combined_pipeline.py --train --predict your_voice.wav")


if __name__ == "__main__":
    main()