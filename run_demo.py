import os
import subprocess
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["DYLD_LIBRARY_PATH"] = "/opt/homebrew/lib"

audio_files = ['/Users/avalos/Documents/Programming/virtuosis/data/input/DementiaNet/dementia/Terry Pratchett/TerryPratchett_0.wav',
 '/Users/avalos/Documents/Programming/virtuosis/data/input/DementiaNet/dementia/David Prowse/DavidProwse_10.wav',
 '/Users/avalos/Documents/Programming/virtuosis/data/input/DementiaNet/dementia/Ray Dolby/RayDolby_0.wav',
 '/Users/avalos/Documents/Programming/virtuosis/data/input/DementiaNet/dementia/Steve Lawrence/SteveLawrence_15.wav',
 '/Users/avalos/Documents/Programming/virtuosis/data/input/DementiaNet/dementia/Maurice Hinchey/mauricehinchey_0_1.wav',
 '/Users/avalos/Documents/Programming/virtuosis/data/input/DementiaNet/dementia/Paul Hornung/paulhornung_0.wav',
 '/Users/avalos/Documents/Programming/virtuosis/data/input/DementiaNet/dementia/Ray Dolby/RayDolby_10.wav',
 '/Users/avalos/Documents/Programming/virtuosis/data/input/DementiaNet/dementia/Ronan O_Rahilly/ronano_rahilly_15_1.wav',
 '/Users/avalos/Documents/Programming/virtuosis/data/input/DementiaNet/dementia/Vampiro/Vampiro_5.wav',
 '/Users/avalos/Documents/Programming/virtuosis/data/input/DementiaNet/dementia/David Milch/DavidMilch_15.wav']

audio_files = ["/Users/avalos/Documents/Programming/virtuosis/data/main_speaker/DementiaNet/dementia/David Prowse/DavidProwse_10.wav"]

for audio_file_path in audio_files:
    basename = os.path.splitext(os.path.basename(audio_file_path))[0]
    output_file = f"out/pred_{basename}.csv"
    output_trans = f"out/trans_{basename}.csv"

    cmd = [
        "python3", "demo.py",
        "--audio_file", audio_file_path,
        "--output_file", output_file,
        "--output_trans", output_trans,
        "--modality", "multimodal"
    ]
    print(" ".join(f'"{arg}"' if os.path.sep in arg else arg for arg in cmd))

    subprocess.run(cmd, check=True)
