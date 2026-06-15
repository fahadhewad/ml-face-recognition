# config.py
# all the knobs in one place, so nothing important is buried in the code

# the distance cutoff for trusting a name
# chosen by sweeping thresholds against a hand labelled sample
# 0.50 was the most permissive value that kept precision at 1.00
THRESHOLD = 0.50

# the face detector and recognition model, per the assessment brief
DETECTOR_BACKEND = "retinaface"
RECOGNITION_MODEL = "Facenet512"

# where things live
REFERENCES_DIR = "references"
EMBEDDINGS_CACHE = "reference_embeddings.npy"

# input and output video paths
INPUT_VIDEO = "nimbus.mp4"
OUTPUT_VIDEO = "output.mp4"

# the five characters we label, must match the folder names in references/
CHARACTERS = ["harry", "ron", "hermione", "mcgonagall", "snape"]
