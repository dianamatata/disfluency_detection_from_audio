import os
import pandas as pd
import time
from utils_disfluency_analysis import load_multimodel_model, load_whisper_model, load_Bert_model, load_acoustic_model, load_audio, run_asr, run_language_based, run_acoustic_based, run_multimodal
from utils_disfluency_analysis import get_spans_per_column, estimate_stuttering

if __name__ == '__main__':

    outfolder = "out"
    modality = "multimodal"
    device = "cpu"  # "mps"
    labels = ["FP", "RP", "RV", "RS", "PW"]

    model_multimodal = load_multimodel_model(device =device)
    if modality == 'language' or modality == 'multimodal':
        model_whisper = load_whisper_model(device =device)
        model_bert = load_Bert_model(device=device)
    if modality == 'acoustic' or modality == 'multimodal':
        model_acoustic = load_acoustic_model(device = device)

    # TODO loop on audiofiles
    audio_file = "/Users/avalos/Documents/Programming/virtuosis/data/main_speaker/DementiaNet/dementia/David Prowse/DavidProwse_10.wav"
    basename = os.path.basename(audio_file)
    audio_waveform, audio_tensor, sr = load_audio(audio_file=audio_file, target_sr=16000, device=device)

    if modality == 'language' or modality == 'multimodal':
        text_df, final_text = run_asr(audio_tensor=audio_tensor, model = model_whisper, language ="en")
        text_df.to_csv(f"{outfolder}/{basename[:-4]}_trans.csv")
        language_emb, preds = run_language_based(audio_file = audio_file, model = model_bert, text_df = text_df, device=device, labels = labels)

    if modality == "acoustic" or modality == "multimodal":
        acoustic_emb, preds = run_acoustic_based(audio_file= audio_file, model=model_acoustic, device=device)

    if modality == 'multimodal':
        preds = run_multimodal(language_emb, acoustic_emb, model = model_multimodal, device=device)

    # Save output
    pred_df = pd.DataFrame(preds.cpu(), columns=labels).astype(int)
    pred_df['frame_time'] = [round(i * 0.02, 2) for i in range(pred_df.shape[0])]
    # pred_df = pred_df.set_index('frame_time')

    # format result:
    result = get_spans_per_column(pred_df, labels, time_col="frame_time", gap=1.0)

    for col, spans in result.items():
        formatted = [f"({s[0]}–{s[1]})" for s in spans]
        print(f"{col}: {', '.join(formatted) if spans else '–'}")

    # estimate stuttering
    print("estimated stuttering: ", estimate_stuttering(text = final_text, max_ngram = 3, verbose = False))


    # TODO add summary that is in the virtuosis notebook
    # TODO put this in a virtuosis notebook
    # TODO provide a summary of this analysis!

    pred_df.to_csv(f"{outfolder}/{basename[:-4]}_pred.csv")


