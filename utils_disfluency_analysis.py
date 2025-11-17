import librosa
import torch
import pandas as pd
import re
import numpy as np
import whisper_timestamped as whisper
from transformers import BertTokenizerFast, BertForTokenClassification, Wav2Vec2FeatureExtractor
from models import AcousticModel, MultimodalModel

def load_whisper_model(device="cpu"):
    model = whisper.load_model('demo_models/asr', device=device)
    model.to(device)
    print('loaded finetuned whisper asr')
    return model

def load_Bert_model(device="cpu"):
    model = BertForTokenClassification.from_pretrained('bert-base-uncased', num_labels=5)
    model.load_state_dict(torch.load('demo_models/language.pt', map_location=device), strict=False)
    print('loaded finetuned language model')
    model.config.output_hidden_states = True
    model.to(device)
    return model

def load_audio(audio_file, target_sr=16000, device="cpu"):
    audio_waveform, sr = librosa.load(audio_file, sr=None, mono=True)
    if sr != target_sr:
        audio_waveform = librosa.resample(audio_waveform, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    audio_tensor = torch.from_numpy(audio_waveform).float().to(device)
    return audio_waveform, audio_tensor, sr

def run_asr(audio_tensor, model, language = "en"):
    result = whisper.transcribe(
        model,
        audio_tensor,
        language=language,
        beam_size=5,
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    )
    final_text = result["text"].lower()
    words = []
    for segment in result["segments"]:
        words += segment["words"]
    text_df = pd.DataFrame(words)
    text_df["text"] = text_df["text"].str.lower()

    return text_df, final_text

def save_results_asr(result):
    print(result)

def convert_word_to_framelevel(audio_file, df, device = "cpu", labels = ['FP', 'RP', 'RV', 'RS', 'PW']):

    # How long does the frame-level output need to be?
    df['end'] = df['end'] + 0.01
    audio_waveform, audio_tensor, sampling_rate = load_audio(audio_file, target_sr=16000, device=device)
    num_frames = len(audio_waveform)
    end = num_frames / sampling_rate

    # Initialize lists for frame-level predictions and embeddings (every 10 ms)
    frame_time = np.arange(0, end, 0.01).tolist()
    num_labels = len(labels)
    frame_pred = [[0] * num_labels] * len(frame_time)
    frame_emb = [[0] * 768] * len(frame_time)

    # Loop through text to convert each word's predictions and embeddings to the frame-level (every 10 ms)
    for idx, row in df.iterrows():
        if pd.isna(row["start"]):
            continue
        start_idx = round(row['start'] * 100)
        end_idx = round(row['end'] * 100)
        end_idx = min(end_idx, len(frame_time))
        frame_pred[start_idx:end_idx] = [[row['pred' + str(pidx)] for pidx in range(num_labels)]] * (end_idx - start_idx)
        frame_emb[start_idx:end_idx] = [[row['emb' + str(eidx)] for eidx in range(768)]] * (end_idx - start_idx)

    # Convert these frame-level predictions and embeddings from every 10 ms to every 20 ms (consistent with WavLM output)
    frame_emb = torch.Tensor(np.array(frame_emb)[::2])
    frame_pred = torch.Tensor(np.array(frame_pred)[::2])

    return frame_emb, frame_pred

def run_language_based(audio_file, model, text_df, device, labels = ['FP', 'RP', 'RV', 'RS', 'PW']):

    # Tokenize the text
    text = ' '.join(text_df['text'])
    tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
    tokens = tokenizer(text, return_tensors="pt")
    input_ids = tokens['input_ids'].to(device)

    # Get Bert output at the word-level
    output = model.forward(input_ids=input_ids)
    probs = torch.sigmoid(output.logits)
    preds = (probs > 0.5).int()[0][1:-1]
    emb = output.hidden_states[-1][0][1:-1]

    # Convert Bert word-level output to a dataframe with word timestamps
    pred_columns = [f"pred{i}" for i in range(preds.shape[1])]
    pred_df = pd.DataFrame(preds.cpu(), columns=pred_columns)
    emb_columns = [f"emb{i}" for i in range(emb.shape[1])]
    emb_df = pd.DataFrame(emb.detach().cpu(), columns=emb_columns)
    df = pd.concat([text_df, pred_df, emb_df], axis=1)

    # Convert dataframe to frame-level output
    frame_emb, frame_pred = convert_word_to_framelevel(audio_file, df, device = device, labels = labels)

    return frame_emb, frame_pred

def load_acoustic_model(device):
    # Initialize WavLM model and load in pre-trained weights
    model = AcousticModel()
    model.load_state_dict(torch.load('demo_models/acoustic.pt', map_location=device))
    model.to(device)
    print('loaded finetuned acoustic model')
    return model

def run_acoustic_based(audio_file, model, device):

    audio_waveform, audio_tensor, sampling_rate = load_audio(audio_file, target_sr=16000, device=device)
    feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1,
                                                 sampling_rate=sampling_rate,
                                                 padding_value=0.0,
                                                 do_normalize=True,
                                                 return_attention_mask=False)
    audio_feats = feature_extractor(audio_tensor, sampling_rate=sampling_rate).input_values[0]
    audio_feats = torch.Tensor(audio_feats).unsqueeze(0)
    audio_feats = audio_feats.to(device)

    # Get WavLM output
    emb, output = model(audio_feats)
    probs = torch.sigmoid(output)
    preds = (probs > 0.5).int()[0]
    emb = emb[0]

    return emb, preds

def load_multimodel_model(device):
    # Initialize multimodal model and load in pre-trained weights
    model = MultimodalModel()
    model.load_state_dict(torch.load('demo_models/multimodal.pt', map_location='cpu'))
    model.to(device)
    print('loaded finetuned multimodal model')
    return model


def run_multimodal(language, acoustic, model, device):
    # Rounding differences may result in slightly different embedding sizes
    # Adjust so they're both the same size
    min_size = min(language.size(0), acoustic.size(0))
    language = language[:min_size].unsqueeze(0)
    acoustic = acoustic[:min_size].unsqueeze(0)

    language = language.to(device)
    acoustic = acoustic.to(device)

    # Get multimodal output
    output = model(language, acoustic)
    probs = torch.sigmoid(output)
    preds = (probs > 0.5).int()[0]

    return preds

def get_spans_per_column(df, labels=["FP", "RP", "RV", "RS", "PW"], time_col="frame_time", gap=1.0):
    results = {}
    for col in labels:
        active = df[df[col] == 1][time_col]
        if active.empty:
            results[col] = []
            continue

        spans = []
        start = active.iloc[0]
        prev = start

        for t in active.iloc[1:]:
            if t - prev > gap:  # break if gap > 1s
                spans.append((start, prev))
                start = t
            prev = t
        spans.append((start, prev))
        results[col] = spans
    return results


def estimate_stuttering(text: str, max_ngram: int = 3, verbose = True) -> int:
    words = re.findall(r"\b\w+\b", text.lower())
    count = 0
    i = 0
    indexes = []
    while i < len(words):
        found = False
        # Check from longest to shortest n-gram
        for n in range(max_ngram, 0, -1):
            # Full repetition like "a b a b"
            if i + 2 * n <= len(words) and words[i : i + n] == words[i + n : i + 2 * n]:
                if verbose:
                    print("Full repetition:", " ".join(words[i : i + max_ngram]))
                count += 1
                i += 2 * n
                index = [f"{i}–{i + n}-{i + 2 * n}"]
                indexes.append(index)
                found = True
                break
            # Partial overlap like "a b c a b"
            for overlap in range(1, n):
                if i + n + overlap <= len(words) and words[i : i + overlap] == words[i + n : i + n + overlap]:
                    if verbose:
                        print("Partial overlap:", " ".join(words[i : i + overlap + max_ngram]))
                    count += 1
                    i += n + overlap
                    index = [f"{i}–{i + overlap}–{i + n + overlap}"]
                    indexes.append(index)
                    found = True
                    break
            if found:
                break
        if not found:
            i += 1
    return count, indexes



