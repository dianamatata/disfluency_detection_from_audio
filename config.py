# ─── Dataset Configs ─────────────────────────────

"""
Diseases:
- AD: Alzheimer's Disease
- PD: Parkinson's Disease
- DP: Depression
-MCI: Mild Cognitive Impairment

Languages:
- en: English
- it: Italian
- es: Spanish
- sk: Slovak
- fr: French
- ch: Chinese

"""

LANG_CODE = None

INFO_MAP = {
    "ADRESS": {"language": "en", "disease": "AD"},
    "ADRESSO": {"language": "en", "disease": "AD"},
    "Androids": {"language": "it", "disease": "DP"},
    "DAIC-WOZ": {"language": "en", "disease": "DP"},
    "DementiaNet": {"language": "en", "disease": "AD"},
    "Dimauro": {"language": "it", "disease": "PD"},
    "EWA-DB": {"language": "sk", "disease": "multiple"},
    "Hahad": {"language": "en", "disease": "PD"},
    "MODMA": {"language": "ch", "disease": "DP"},
    "NCMMSC2021": {"language": "ch", "disease": "multiple"},
    "Neurovoz": {"language": "es", "disease": "PD"},
    "NCMMSC2021": {"language": "ch", "disease": "multiple"},
    "SJTU-YONGFU": {"language": "en", "disease": "PD"},
    "Virtuosis": {"language": "multiple", "disease": "DP"},
    "YouTube": {"language": "ch", "disease": "PD"},
}

DATASETS = {
    "Alzheimer": {
        "DementiaNet": {"language": "English", "task": "spontaneous speech", "datasize": "84 AD, 91 HC"},
        "Adresso": {"language": "English", "task": "spontaneous speech", "datasize": "?"},
        "Adress": {"language": "English", "task": "spontaneous speech", "datasize": "?"},
    },
    "Parkinson": {
        "Dimauro": {"language": "Italian", "task": ["sustained vowel", "reading passage"], "datasize": "28?"},
        "Hadad": {"language": "English", "task": "interviewing", "datasize": "17?"},
        "Neurovoz": {"language": "Spanish", "task": ["sustained vowel", "spontaneous speech"], "datasize": "23?"},
    },
    "Depression": {
        "DAIC-WOZ": {"language": "English", "task": "interviewing", "datasize": "42?"},
        "MODMA": {"language": "Mandarin", "task": ["interviewing", "picture description"], "datasize": "23?"},
    },
}
# ─── Speech to Text Models ─────────────────────────────


MODEL_MAP = {
    "es": "facebook/wav2vec2-large-xlsr-53-spanish",
    "en": "facebook/wav2vec2-large-960h-lv60-self",
    "sk": "infinitejoy/wav2vec2-large-xls-r-300m-slovak",
    "fr": "facebook/wav2vec2-large-xlsr-53-french",
    "de": "facebook/wav2vec2-large-xlsr-53-german",
    "it": "facebook/wav2vec2-large-xlsr-53-italian",
}

RESULTS_KEY_TO_CONFIG = {
    "mean_intensity_db": "volume",
    "F0_std": "monotony",
    "F2_range": "articulation",
    "speech_rate": "speech_rate",
    "speech_rate_stdev": "speech_rate_stdev",
    "avg_pause_duration_ms": "pause_duration",
    "pause_duration_stdev_ms": "pause_duration_stdev",
    "HNR": "voice_quality",
    "stuttering": "stuttering",
}

AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".flac", ".ogg")
